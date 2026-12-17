"""Verify the published results or rebuild them from the frozen Git sample."""

import argparse
import math
import subprocess
import sys
from pathlib import Path

from experiment import summarize
from inputs import load_sample, read_json, restore_cache


ROOT = Path(__file__).resolve().parent
RECORDED = ROOT / "recorded"
HISTORICAL_OUTPUTS = ("historical.json", "enrichment.json", "structural-checks.json", "three-calendars.json")


def compare(actual, expected, field):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"Different keys in {field}")
        for key, value in expected.items():
            compare(actual[key], value, f"{field}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"Different list length in {field}")
        for index, value in enumerate(expected):
            compare(actual[index], value, f"{field}[{index}]")
    elif isinstance(expected, float):
        if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"Different value in {field}: {actual} vs {expected}")
    elif actual != expected:
        raise ValueError(f"Different value in {field}: {actual} vs {expected}")


def verify():
    sample = load_sample(ROOT / "sample.json.gz")
    historical = read_json(RECORDED / "historical.json")
    structural = read_json(RECORDED / "structural-checks.json")
    calendars = read_json(RECORDED / "three-calendars.json")
    audit = read_json(RECORDED / "privacy-audit.json")
    if len(sample["repositories"]) != 10_000:
        raise ValueError("A pinned repository is missing from the sampling manifest.")
    compare(historical["coverage"]["core"]["90"], calendars["artifact"]["rates"]["placement"],
            "original in-scope coverage")
    compare(structural["artifact_window"]["rates"], calendars["artifact"]["rates"], "artifact rates")
    compare(structural["repository_window"]["rates"], calendars["repository"]["rates"], "repository rates")
    for name in ("artifact", "repository", "fixed_cutoff"):
        row = calendars[name]["complete_90_day_outcomes"]
        compare(row["edit"] + row["deletion_before_edit"] + row["neither"], row["n"], f"{name} outcomes")
        compare(row["edit"] / row["n"], calendars[name]["rates"]["placement"]["rate"], f"{name} edit rate")
    compare(audit["controlled"]["prompt_hashes_verified"], 48, "synthetic audit sessions")
    trials = summarize(RECORDED / "controlled-runs.jsonl")
    compare(trials, read_json(RECORDED / "synthetic-layout.json"), "synthetic experiment")
    print("Recorded calendar comparisons and synthetic session summaries verified.", flush=True)


def run_script(script, *arguments):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, arguments)], cwd=ROOT, check=True)


def rebuild(args):
    work = args.work.expanduser().resolve()
    clones = args.clones.expanduser().resolve()
    sample = ROOT / "sample.json.gz"
    work.mkdir(parents=True, exist_ok=True)
    if args.download_repositories:
        restore_cache(load_sample(sample), clones, workers=args.git_workers)
    if not clones.is_dir():
        raise FileNotFoundError("Provide the bare Git cache or use --download-repositories.")

    lineages = args.lineages.expanduser().resolve() if args.lineages else work / "lineages.jsonl.gz"
    if not args.lineages:
        run_script("histories.py", "--sample", sample, "--clones", clones,
                   "--output", lineages, "--workers", args.git_workers)
    calendar = args.repository_end.expanduser().resolve() if args.repository_end else work / "repository-end.json"
    if not args.repository_end:
        run_script("repository_calendar.py", "--sample", sample, "--clones", clones,
                   "--output", calendar, "--workers", args.git_workers)
    run_script("analysis.py", "--histories", lineages, "--output", work / "historical.json",
               "--workers", args.model_workers)
    run_script("cases.py", "--lineages", lineages, "--clones", clones, "--output", work / "enrichment.json",
               "--workers", args.git_workers)
    run_script("review_analysis.py", "--lineages", lineages, "--repository-end", calendar,
               "--output", work / "structural-checks.json", "--workers", args.model_workers)
    run_script("fixed_cutoff.py", "--lineages", lineages, "--repository-end", calendar,
               "--recorded", RECORDED / "recorded-calendars.json",
               "--output", work / "three-calendars.json", "--workers", args.model_workers)
    for name in HISTORICAL_OUTPUTS:
        actual = read_json(work / name)
        expected = read_json(RECORDED / name)
        if name == "historical.json":
            actual.pop("software")
            expected.pop("software")
        compare(actual, expected, name)
        print(f"{name} matches the archived aggregate results.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("verify", help="Check the published aggregate results without downloading Git histories.")
    rerun = modes.add_parser("rebuild", help="Recompute the historical analyses.")
    rerun.add_argument("--work", type=Path, required=True)
    rerun.add_argument("--clones", type=Path, required=True)
    rerun.add_argument("--download-repositories", action="store_true")
    rerun.add_argument("--lineages", type=Path, help="Reuse extracted lineages from this exact frozen sample.")
    rerun.add_argument("--repository-end", type=Path, help="Reuse the repository calendar from the same sample.")
    rerun.add_argument("--git-workers", type=int, default=12)
    rerun.add_argument("--model-workers", type=int, default=8)
    args = parser.parse_args()
    verify()
    if args.mode == "rebuild":
        rebuild(args)


if __name__ == "__main__":
    main()
