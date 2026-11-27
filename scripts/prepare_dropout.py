"""Rebuild R07 depth images with the recorded rectangles and file hashes."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image

from assets import ROOT, config, write_bytes


def apply_rectangle(source: Path, target: Path, record: dict, expected: str) -> None:
    data = source.read_bytes()
    if sha256(data).hexdigest() != record["original_sha256"]:
        raise ValueError(f"Original depth hash differs: {source}")
    with Image.open(BytesIO(data)) as image:
        if image.mode != "RGB" or list(image.size) != record["size_wh"]:
            raise ValueError(f"Original depth geometry differs: {source}")
        if record["box_xyxy"] is not None:
            image.paste((0, 0, 0), tuple(record["box_xyxy"]))
            encoded = BytesIO()
            image.save(encoded, format="PNG", compress_level=6)
            data = encoded.getvalue()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Generated PNG hash differs. Use the recorded Pillow environment: {target}")
    write_bytes(target, data)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--depth-cache", type=Path, default=ROOT / "artifacts" / "r04-depth")
    cli.add_argument("--r06", type=Path, default=ROOT / "artifacts" / "align-main-seed42")
    cli.add_argument("--output", type=Path, default=ROOT / "artifacts" / "depth-robustness-seed42")
    cli.add_argument("--part", choices=("all", "eval", "train"), default="all")
    args = cli.parse_args()
    manifest = config("r07-depth")
    if args.part in ("all", "eval"):
        rows = [row for task in manifest["tasks"].values() for row in task]
        for row in rows:
            path = row["depth_path"]
            apply_rectangle(args.depth_cache / path, args.output / "perturbed-depth-cache" / path,
                            row, row["perturbed_sha256"])
        print(f"Verified {len(rows)} perturbed benchmark depth maps.", flush=True)
    if args.part in ("all", "train"):
        for row in manifest["train"]:
            name = row["depth_file"]
            apply_rectangle(args.r06 / "data" / "Simulator" / "depth" / name,
                            args.output / "train-depth-mixed" / name, row, row["mixed_sha256"])
        for name in ("train.json", "validation.json"):
            write_bytes(args.output / name, (args.r06 / name).read_bytes())
        print(f"Verified {len(manifest['train'])} mixed training depth maps.", flush=True)


if __name__ == "__main__":
    main()
