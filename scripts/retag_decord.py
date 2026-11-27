"""Repack the pinned Decord wheel with its published Python 3 tag."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from assets import digest

ORIGINAL_SHA256 = "51997f20be8958e23b7c4061ba45d0efcd86bffd5fe81c695d0befee0d442976"


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if digest(args.original) != ORIGINAL_SHA256:
        raise ValueError("The wheel does not match the pinned Decord 0.6.0 release")
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="decord-repack-") as directory:
        root = Path(directory)
        with ZipFile(args.original) as archive:
            if not all((root / name).resolve().is_relative_to(root) for name in archive.namelist()):
                raise ValueError("Unexpected wheel archive layout")
            archive.extractall(root)

        metadata = root / "decord-0.6.0.dist-info" / "WHEEL"
        data = metadata.read_text(encoding="utf-8")
        original = "Tag: cp36-cp36m-manylinux2010_x86_64"
        if data.count(original) != 1 or not (root / "decord" / "libdecord.so").is_file():
            raise ValueError("Unexpected Decord wheel tag or layout")
        metadata.write_text(data.replace(original, "Tag: py3-none-manylinux2010_x86_64"), encoding="utf-8")
        subprocess.run([sys.executable, "-m", "wheel", "pack", "--dest-dir", str(args.output),
                        str(root)], check=True)


if __name__ == "__main__":
    main()
