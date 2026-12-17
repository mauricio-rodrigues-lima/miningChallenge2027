"""Compare 90-day observation calendars on the original lineages."""

import argparse
import json
from pathlib import Path

from analysis import component_labels, eligible
from histories import CUTOFF, DAY
from review_analysis import followup, predict, read_features


def short_outcomes(frame, summary):
    cohort = eligible(frame, 90)
    horizon = 90 * DAY
    edited = cohort["first_edit"].le(horizon)
    deleted = cohort["deleted"].le(horizon) & ~edited
    summary["complete_90_day_outcomes"] = {
        "edit": int(edited.sum()), "deletion_before_edit": int(deleted.sum()),
        "neither": int((~edited & ~deleted).sum()), "n": len(cohort),
    }
    assert summary["complete_90_day_outcomes"]["edit"] == summary["rates"]["placement"]["edited"]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lineages", "recorded", "repository-end", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    old = json.loads(args.recorded.read_text(encoding="utf-8"))
    latest = json.loads(args.repository_end.read_text(encoding="utf-8"))
    frame = read_features(args.lineages)
    frame["component"] = component_labels(frame)
    core = frame[frame["core"]]
    artifact = short_outcomes(core, followup(core))
    repo_follow = core["repo"].map(latest) - core["start"]
    assert repo_follow.ge(core["follow"]).all()
    repository = core.assign(follow=repo_follow)
    repo_results = short_outcomes(repository, followup(repository))
    assert json.loads(json.dumps(artifact["incidence"])) == old["artifact_window"]["incidence"]
    assert json.loads(json.dumps(repo_results["incidence"])) == old["repository_window"]["incidence"]
    assert artifact["rates"] == old["artifact_window"]["rates"]
    assert repo_results["rates"] == old["repository_window"]["rates"]
    cutoff = core.assign(follow=CUTOFF - core["start"])
    assert cutoff["follow"].ge(repository["follow"]).all()
    fixed = short_outcomes(cutoff, followup(cutoff))
    assert fixed["has_calendar_room"] == 0

    result = {"artifact": artifact, "repository": repo_results, "fixed_cutoff": fixed}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Three observation calendars compared.", flush=True)
    for label, selection in result.items():
        print(label, selection["complete_90_day_outcomes"], selection["rates"]["hash_weighted_rate"], flush=True)
    print("Refitting the future test under two wider calendars.", flush=True)
    future = {}
    for label, cohort in (("repository", repository), ("fixed_cutoff", cutoff)):
        complete = eligible(cohort, 90)
        largest = complete["component"].value_counts().index[0]
        future[label] = predict(complete, args.workers, largest=largest, kinds=("future",))["future"]
        print(f"{label} future test: {future[label]['test']} held-out placements", flush=True)
    result["future_prediction"] = future
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
