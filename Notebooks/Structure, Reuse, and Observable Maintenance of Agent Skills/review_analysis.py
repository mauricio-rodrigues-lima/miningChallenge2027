"""Aggregate additional checks for the full-length review revision."""

import argparse
import gzip
import json
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analysis import (
    CONTEXT, EMPTY, SEED, STRUCTURE, component_labels, coverage, eligible,
    incidence, outcome, paired_brier, score, split,
)
from histories import CUTOFF, DAY


HORIZON = 90 * DAY
LINEAGE_FIELDS = ("repo", "path", "sha", "start", "follow", "deleted", "first_edit",
                  "addition", "core", "age", "activity")
TEXT_FIELDS = ("words", "headings", "fences", "links", "todo", "characters")


def read_features(path):
    batches = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        while lines := list(islice(stream, 30_000)):
            rows = []
            for line in lines:
                row = json.loads(line)
                features = row["text"] or {}
                rows.append(tuple(row[field] for field in LINEAGE_FIELDS)
                            + tuple(features.get(field) for field in TEXT_FIELDS))
            batches.append(pd.DataFrame.from_records(rows, columns=LINEAGE_FIELDS + TEXT_FIELDS))
    frame = pd.concat(batches, ignore_index=True)
    numeric = ["deleted", "first_edit", "words", "headings", "fences", "links", "characters"]
    frame[numeric] = frame[numeric].apply(pd.to_numeric)
    frame["log_words"] = np.log1p(frame["words"])
    frame["log_activity"] = np.log1p(frame["activity"])
    frame["log_age"] = np.log1p(frame["age"])
    frame["todo"] = frame["todo"].eq(True).astype(float)
    return frame


def rates(cohort):
    ordered = cohort.assign(edited=outcome(cohort, 90)).sort_values(["start", "repo", "path", "sha"])
    by_hash = ordered.groupby("sha", sort=False)["edited"].agg(["mean", "first", "size"])
    return {
        "placement": coverage(cohort, 90),
        "hashes": len(by_hash),
        "repeated_hashes": int(by_hash["size"].gt(1).sum()),
        "placements_with_repeat": int(by_hash.loc[by_hash["size"].gt(1), "size"].sum()),
        "hash_weighted_rate": float(by_hash["mean"].mean()),
        "earliest_edited": int(by_hash["first"].sum()),
        "earliest_rate": float(by_hash["first"].mean()),
    }


def followup(core):
    additions = core[core["addition"]]
    measured = additions[additions["words"].notna()]
    short = measured[measured["follow"].lt(HORIZON)]
    known_edit = short["first_edit"].le(short["follow"])
    known_deletion = short["deleted"].le(short["follow"]) & ~known_edit
    return {
        "all_lineages": len(core),
        "non_additions": len(core) - len(additions),
        "additions": len(additions),
        "unmeasured_additions": len(additions) - len(measured),
        "measured_additions": len(measured),
        "complete": len(measured) - len(short),
        "short": len(short),
        "starts_too_late": int(short["start"].gt(CUTOFF - HORIZON).sum()),
        "has_calendar_room": int(short["start"].le(CUTOFF - HORIZON).sum()),
        "short_with_edit": int(known_edit.sum()),
        "short_with_deletion_before_edit": int(known_deletion.sum()),
        "short_with_neither": int((~known_edit & ~known_deletion).sum()),
        "incidence": incidence(core),
        "rates": rates(eligible(core, 90)),
    }


def largest_summary(cohort, labels):
    members = labels.eq(labels.value_counts().index[0])
    return {
        "component_count": int(labels.nunique()),
        "largest_lineages": int(members.sum()),
        "largest_repositories": int(cohort.loc[members, "repo"].nunique()),
        "largest_rate": float(outcome(cohort.loc[members], 90).mean()),
    }


def graph_checks(frame, cohort):
    core = frame[frame["core"]]
    canonical_hashes = core.loc[core["characters"].gt(0) & ~core["sha"].isin(EMPTY), "sha"]
    same_canonical_hashes = frame[frame["sha"].isin(canonical_hashes)]
    known_labels = (same_canonical_hashes[["repo"]]
                    .assign(label=component_labels(same_canonical_hashes))
                    .drop_duplicates("repo").set_index("repo")["label"])
    canonical_hash_labels = cohort["repo"].map(known_labels).fillna(cohort["repo"])
    return {
        "all": largest_summary(cohort, cohort["component"]),
        "hash_present_in_canonical": largest_summary(cohort, canonical_hash_labels),
        "canonical_edges_only": largest_summary(cohort, component_labels(core).loc[cohort.index]),
    }


def heading_result(frame, kind):
    predictors = frame[CONTEXT + STRUCTURE].to_numpy(dtype=float)
    standardized = StandardScaler().fit_transform(predictors)
    data = sm.add_constant(standardized)
    fitted = sm.GLM(outcome(frame, 90), data, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": frame["component"].astype(str)},
    )
    heading = 1 + len(CONTEXT)
    return {
        "kind": kind, "placements": len(frame), "edit_rate": float(outcome(frame, 90).mean()),
        "median_headings_per_100_words": float(frame["headings"].median()),
        "without_headings_rate": float(frame["headings"].eq(0).mean()),
        "heading_sd": float(np.std(predictors[:, len(CONTEXT)])),
        "heading_odds_ratio": float(np.exp(fitted.params[heading])),
        "heading_interval": np.exp(fitted.conf_int()[heading]).tolist(),
    }


def heading_checks(frame):
    cohort = eligible(frame, 90)
    other = cohort[~cohort["core"]]
    skill_folder = other["path"].str.casefold().str.contains(r"(?:^|/)skills/")
    md = other["path"].str.casefold().str.endswith(".md")
    return [heading_result(subset, name) for name, subset in (
        ("canonical", cohort[cohort["core"]]), ("pooled", cohort),
        ("noncanonical", other), ("skill_folder_markdown", other[skill_folder & md]),
        ("skill_folder_other", other[skill_folder & ~md]), ("other_guidance", other[~skill_folder]),
    )]


def component_delta(y, context, structure, blocks):
    difference = (y - structure) ** 2 - (y - context) ** 2
    per_block = pd.Series(difference).groupby(blocks).mean().to_numpy()
    interval = None
    if len(per_block) > 1:
        rng = np.random.default_rng(SEED)
        index = rng.integers(0, len(per_block), size=(500, len(per_block)))
        interval = np.quantile(per_block[index].mean(axis=1), [.025, .975]).tolist()
    return {"difference": float(per_block.mean()), "interval": interval}


def prediction_stats(y, context, structure, repo, blocks):
    result = {"lineages": len(y), "components": len(set(blocks)), "prevalence": float(y.mean())}
    for name, predicted in (("context", context), ("structure", structure)):
        losses = pd.Series((y - predicted) ** 2)
        result[name] = {"component_brier": float(losses.groupby(blocks).mean().mean())}
        if len(set(y)) > 1:
            result[name].update(score(y, predicted, repo))
        else:
            result[name]["brier"] = float(losses.mean())
    # One component yields a point estimate only.
    result.update(paired_brier(y, context, structure, blocks))
    if len(set(blocks)) == 1:
        result["interval"] = None
    result["component_difference"] = component_delta(y, context, structure, blocks)
    return result


def predict(cohort, workers, largest=None, kinds=("future", "grouped")):
    y = outcome(cohort, 90)
    result = {}
    for kind in kinds:
        train, test, cutoff = split(cohort, kind)
        test_rows = cohort.iloc[test]
        blocks = test_rows["component"].to_numpy()
        repo = test_rows["repo"].to_numpy()
        summary = {
            "train": len(train), "test": len(test), "test_components": len(set(blocks)),
            "cutoff": cutoff, "train_prevalence": float(y[train].mean()),
            "prevalence_baseline": score(y[test], np.full(len(test), y[train].mean()), repo),
        }
        groups = {"all": np.ones(len(test), dtype=bool)}
        if largest is not None:
            groups.update(largest=blocks == largest, others=blocks != largest)
        for model in ("logistic", "forest"):
            predictions = []
            for fields in (CONTEXT, CONTEXT + STRUCTURE):
                algorithm = (
                    LogisticRegression(max_iter=400, random_state=SEED) if model == "logistic"
                    else RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=10,
                                                random_state=SEED, n_jobs=workers)
                )
                design = cohort[fields].to_numpy(dtype=float)
                pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), algorithm)
                pipeline.fit(design[train], y[train])
                predictions.append(pipeline.predict_proba(design[test])[:, 1])
            summary[model] = {
                name: prediction_stats(y[test][mask], predictions[0][mask], predictions[1][mask],
                                       repo[mask], blocks[mask])
                for name, mask in groups.items() if mask.any()
            }
        result[kind] = summary
    return result


def safe_write(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lineages", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repository-end", type=Path,
                        help="Optional local repository calendars from repository_calendar.py.")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    frame = read_features(args.lineages)
    frame["component"] = component_labels(frame)
    core = frame[frame["core"]]
    result = {"artifact_window": followup(core)}
    cohort = eligible(core, 90)
    largest = cohort["component"].value_counts().index[0]
    print("Counting follow-up and exact-content links", flush=True)
    result["reuse_graph"] = graph_checks(frame, cohort)
    if args.repository_end:
        dates = json.loads(args.repository_end.read_text(encoding="utf-8"))
        follow = core["repo"].map(dates) - core["start"]
        assert follow.notna().all() and follow.ge(core["follow"]).all()
        core_wide = core.assign(follow=follow)
        result["repository_window"] = followup(core_wide)
        result["repository_window"]["newly_eligible"] = coverage(
            eligible(core_wide.loc[core["follow"].lt(HORIZON)], 90), 90,
        )
    print("Estimating heading associations by file scope", flush=True)
    result["headings"] = heading_checks(frame)
    safe_write(args.output, result)
    result["prediction"] = {}
    sensitivity = {
        "all": cohort,
        "earliest": cohort.sort_values(["start", "repo", "path", "sha"]).drop_duplicates("sha"),
        "outside": cohort[cohort["component"] != largest],
    }
    for key, sample in sensitivity.items():
        print(f"Scoring held-out predictions: {key}", flush=True)
        result["prediction"][key] = predict(sample, args.workers, largest if key == "all" else None)
        safe_write(args.output, result)


if __name__ == "__main__":
    main()
