"""Extract only the RGB-D pairs in the locked R05 and R06 splits."""

from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import tarfile
from concurrent.futures import ThreadPoolExecutor

import ijson
from PIL import Image

from assets import ROOT, config, digest, write_json, write_bytes

RUN_DIR = {"smoke": "align-smoke", "train": "align-main-seed42", "validation": "align-main-seed42"}


def extract_media(source: Path, output: Path, kind: str, splits: dict) -> None:
    filename_field, hash_field = ("rgb_file", "rgb_sha256") if kind == "image" else ("depth_file", "depth_sha256")
    prefix = PurePosixPath("RefSpatial") / "Simulator" / kind
    wanted = {}
    for split, rows in splits.items():
        for row in rows:
            filename = PurePosixPath(row[filename_field])
            if filename.is_absolute() or ".." in filename.parts:
                raise ValueError(f"Unexpected filename: {filename}")
            target = output / RUN_DIR[split] / "data" / "Simulator" / kind / filename
            wanted.setdefault(str(prefix / filename), {})[target] = row

    with tarfile.open(source / kind / f"{kind}.tar.gz", "r|gz") as archive:
        for member in archive:
            targets = wanted.pop(member.name, None)
            if targets is None:
                continue
            if not member.isfile():
                raise ValueError(f"Unexpected archive entry type: {member.name}")
            with archive.extractfile(member) as entry:
                content = entry.read()
            for target, row in targets.items():
                write_bytes(target, content)
                if digest(target) != row[hash_field]:
                    raise ValueError(f"Media hash differs: {target}")
                with Image.open(target) as image:
                    image.load()
                    if list(image.size) != row["size_wh"]:
                        raise ValueError(f"Media resolution differs: {target}")
            if not wanted:
                break
    if wanted:
        raise ValueError(f"{len(wanted)} selected {kind} files missing from archive")


def select_questions(metadata: Path, splits: dict) -> dict:
    remaining = {row["metadata_row"] for rows in splits.values() for row in rows}
    found = {}
    with metadata.open("rb") as stream:
        for index, row in enumerate(ijson.items(stream, "item", use_float=True), start=1):
            if index in remaining:
                found[index] = {key: row[key] for key in ("id", "image", "depth")}
                found[index]["conversations"] = row["conversations"][:2]
                remaining.remove(index)
                if not remaining:
                    break
    if remaining:
        raise ValueError(f"Missing {len(remaining)} locked metadata rows")
    selected = {}
    for split, rows in splits.items():
        selected[split] = []
        for row in rows:
            question = found[row["metadata_row"]]
            if (question["id"], question["image"], question["depth"]) != (
                row["id"], [row["rgb_file"]], [row["depth_file"]]
            ):
                raise ValueError(f"Mismatched metadata entry: {row['id']}")
            selected[split].append(question)
    return selected


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=ROOT / ".assets" / "RefSpatial" / "Simulator")
    cli.add_argument("--output", type=Path, default=ROOT / "artifacts")
    cli.add_argument("--run", required=True, choices=("r05", "r06", "both"))
    args = cli.parse_args()

    frozen = config("simulator-splits")
    names = {"r05": ("smoke",), "r06": ("train", "validation"), "both": tuple(RUN_DIR)}[args.run]
    splits = {name: frozen["splits"][name] for name in names}
    selected = select_questions(args.source / "metadata.json", splits)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(extract_media, args.source, args.output, kind, splits) for kind in ("image", "depth")]
        for job in jobs:
            job.result()

    for name, rows in selected.items():
        target = args.output / RUN_DIR[name] / f"{name}.json"
        write_json(target, rows)
        if digest(target) != frozen["questions_sha256"][name]:
            raise ValueError(f"Question JSON hash differs: {target}")
        print(f"{name}: verified {len(rows)} RGB-D pairs and the locked question file", flush=True)


if __name__ == "__main__":
    main()
