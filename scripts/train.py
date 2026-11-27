"""Launch the locked single-GPU projector training runs in fresh attempt directories."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

from assets import ROOT, config, write_json

R07_ARMS = ("clean-trained", "noise-trained")


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", choices=("r05", "r06", "r07"))
    cli.add_argument("--upstream", type=Path, default=ROOT / ".upstream" / "RoboRefer")
    cli.add_argument("--weights", type=Path, default=ROOT / ".assets" / "weights" / "RoboRefer-2B-SFT")
    cli.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    cli.add_argument("--candidate", choices=tuple(config("r06")["training_candidates"]), default="lr5e-5-s50")
    cli.add_argument("--arm", choices=R07_ARMS)
    args = cli.parse_args()
    if (args.run == "r07") != bool(args.arm):
        cli.error("--arm is required for R07 and applies only to R07")
    if args.run != "r06" and args.candidate != "lr5e-5-s50":
        cli.error("The 75-step candidate applies only to R06")

    upstream = args.upstream.resolve()
    weights = args.weights.resolve()
    artifacts = args.artifacts.resolve()
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=upstream, text=True).strip()
    if source_commit != config("upstream")["commit"]:
        raise ValueError(f"Unexpected RoboRefer source commit: {source_commit}")
    if not (weights / "config.json").is_file():
        raise FileNotFoundError(weights / "config.json")

    recipe = config(args.run)
    options = recipe["training_cli"].copy()
    if args.run == "r05":
        run_dir = artifacts / "align-smoke"
        attempt = run_dir / "attempts" / "r05"
        prerequisites = [run_dir / "smoke.json", run_dir / "data" / "Simulator" / "image"]
    else:
        run_dir = artifacts / ("align-main-seed42" if args.run == "r06" else "depth-robustness-seed42")
        attempt = run_dir / "attempts" / (args.arm or args.candidate)
        candidate = recipe["training_candidates"][args.candidate]
        options.update({key: candidate[key] for key in ("learning_rate", "max_steps")})
        prerequisites = [run_dir / "train.json", run_dir / "validation.json"]
        if args.arm == "noise-trained":
            prerequisites.append(run_dir / "train-depth-mixed")
    for path in prerequisites:
        if not path.exists():
            raise FileNotFoundError(path)

    attempt.mkdir(parents=True, exist_ok=False)
    if args.run != "r05":
        write_json(run_dir / "run-lock.json", recipe)
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.update(
        PYTHONPATH=str(upstream), R05_RESULTS=str(run_dir), R05_ATTEMPT=str(attempt),
        R05_BASE=str(weights), R06_CANDIDATE=args.candidate,
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled",
        PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4",
    )
    if args.arm:
        env["R07_ARM"] = args.arm
    entry = ROOT / "scripts" / f"train_{args.run}.py"
    options.update(model_name_or_path=str(weights), output_dir=str(attempt / "trainer"))
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1", str(entry)]
    for option, value in options.items():
        command.extend([f"--{option}", str(value)])

    log = attempt / "training.log"
    with log.open("x", encoding="utf-8") as output, subprocess.Popen(
        command, cwd=upstream, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace",
    ) as process:
        for line in process.stdout:
            output.write(line)
            output.flush()
            print(line, end="", flush=True)
        if process.wait():
            raise SystemExit(f"Training failed. See {log}")
    for name in ("projector.safetensors", "training-audit.json"):
        if (attempt / name).stat().st_size == 0:
            raise ValueError(f"Empty training artifact: {attempt / name}")
    print(f"Checkpoint and training audit: {attempt}", flush=True)


if __name__ == "__main__":
    main()
