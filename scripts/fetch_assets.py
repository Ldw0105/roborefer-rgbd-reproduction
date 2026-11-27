"""Download exact Hugging Face revisions and verify the file manifests."""

from __future__ import annotations

import argparse
from pathlib import Path

from assets import ROOT, benchmark_files, config, verify_file

ASSETS = ("benchmark", "masks", "sft", "depth", "simulator")


def specification(name: str):
    if name in ("benchmark", "masks"):
        source = config("benchmark-files")
        return source, "dataset", "RefSpatial-Bench", benchmark_files(masks_only=name == "masks")
    if name == "sft":
        source = config("sft-files")
        return source, "model", "weights/RoboRefer-2B-SFT", source["files"]
    if name == "depth":
        source = config("depth-model")
        return source, "model", "weights/depth-anything-v2-large", [
            dict(source, path=source["filename"]),
        ]
    source = config("simulator-files")
    return source, "dataset", "RefSpatial", source["files"]


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("assets", nargs="+", choices=ASSETS)
    cli.add_argument("--output", type=Path, default=ROOT / ".assets")
    cli.add_argument("--verify-only", action="store_true")
    args = cli.parse_args()
    if not args.verify_only:
        from huggingface_hub import snapshot_download

    for name in dict.fromkeys(args.assets):
        pin, kind, subdir, files = specification(name)
        target = args.output / subdir
        if not args.verify_only:
            snapshot_download(repo_id=pin["repo"], repo_type=kind, revision=pin["revision"],
                              local_dir=target, allow_patterns=[entry["path"] for entry in files])
        for row in files:
            verify_file(target / row["path"], row)
        print(f"{name}: verified {len(files)} files in {target}", flush=True)


if __name__ == "__main__":
    main()
