"""Run the pinned RoboRefer scorer against each archived prediction file."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from assets import ROOT, benchmark_files, config, digest, read_json, verify_file

SCORE = re.compile(r"Accuracy: ([0-9.]+), Evaluated: ([0-9]+), Total: ([0-9]+)")


def run_official(scorer: Path, work: Path, run: str, task: str) -> str:
    completed = subprocess.run(
        [sys.executable, str(scorer), "--model_name", run, "--task_name", task],
        cwd=work, capture_output=True, text=True,
    )
    if completed.returncode:
        raise RuntimeError(f"{run} {task}\n{completed.stdout}\n{completed.stderr}")
    return completed.stdout.strip()


def main() -> None:
    scores = read_json(ROOT / "results" / "official-scores.json")["scores"]
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--upstream", type=Path, default=ROOT / ".upstream" / "RoboRefer")
    cli.add_argument("--benchmark", type=Path, default=ROOT / ".assets" / "RefSpatial-Bench")
    cli.add_argument("--run", action="append", choices=sorted({row["run"] for row in scores}))
    args = cli.parse_args()
    if args.run:
        scores = [row for row in scores if row["run"] in args.run]

    upstream = config("upstream")
    scorer = args.upstream.resolve() / upstream["scorer"]
    if digest(scorer) != upstream["scorer_sha256"]:
        raise ValueError(f"Scorer SHA-256 does not match the upstream revision: {scorer}")

    benchmark = args.benchmark.resolve()
    with TemporaryDirectory(prefix="roborefer-replay-") as directory:
        work = Path(directory)
        for row in benchmark_files({score["task"] for score in scores}, masks_only=True):
            source = benchmark / row["path"]
            verify_file(source, row)
            target = work / "RefSpatial-Bench" / row["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)

        for row in scores:
            run, task = row["run"], row["task"]
            source = ROOT / row["predictions"]
            if digest(source) != row["sha256"]:
                raise ValueError(f"Prediction SHA-256 mismatch: {source}")
            target = work / "outputs" / run / f"{task}.jsonl"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            result = run_official(scorer, work, run, task)
            expected = (row["accuracy"], str(row["evaluated"]), str(row["total"]))
            if SCORE.findall(result) != [expected]:
                raise ValueError(f"{run} {task}: expected {expected}, got {result}")
            print(f"{run} {task} {result}", flush=True)

    print(f"Verified {len(scores)} official results.")


if __name__ == "__main__":
    main()
