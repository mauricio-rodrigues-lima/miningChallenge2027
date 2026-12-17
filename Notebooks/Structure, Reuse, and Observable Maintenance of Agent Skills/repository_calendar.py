"""Find the last observable author time at the study's frozen Git tips."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from histories import CUTOFF, git_command
from inputs import GIT_ENV, cache_path, load_sample


def last_author_time(record, clones):
    path = cache_path(clones, record["repository"])
    command = git_command(
        path, "log", "--format=%at", "--no-patch", "--no-show-signature",
        "--no-notes", "--stdin", "--",
    )
    try:
        result = subprocess.run(
            command, input=("\n".join(record["refs"]) + "\n").encode("ascii"),
            capture_output=True, check=True, env=GIT_ENV, timeout=240,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError("Could not read one pinned Git history.") from error
    times = map(int, result.stdout.split())
    return max((timestamp for timestamp in times if timestamp <= CUTOFF), default=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--clones", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    records = load_sample(args.sample)["repositories"]
    dates = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        observed = pool.map(lambda record: last_author_time(record, args.clones), records)
        for seen, (record, timestamp) in enumerate(zip(records, observed), start=1):
            dates[record["repository"]] = timestamp
            if seen % 500 == 0 or seen == len(records):
                print(f"Repository calendars: {seen:,}/{len(records):,}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".partial")
    temporary.write_text(json.dumps(dates) + "\n", encoding="utf-8")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
