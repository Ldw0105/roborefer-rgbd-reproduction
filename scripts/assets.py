from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def config(name: str):
    return read_json(ROOT / "configs" / f"{name}.json")


def digest(path: Path, *, git_blob: bool = False) -> str:
    hasher = hashlib.sha1() if git_blob else hashlib.sha256()
    if git_blob:
        hasher.update(f"blob {path.stat().st_size}\0".encode("ascii"))
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def verify_file(path: Path, row: dict) -> None:
    expected_size = row.get("bytes", row.get("size_bytes"))
    if path.stat().st_size != expected_size:
        raise ValueError(f"Incorrect file size: {path}")
    expected_sha256 = row.get("sha256")
    if expected_sha256:
        if digest(path) != expected_sha256:
            raise ValueError(f"SHA-256 mismatch: {path}")
    elif digest(path, git_blob=True) != row["git_blob"]:
        raise ValueError(f"Git blob mismatch: {path}")


def benchmark_files(tasks=None, *, masks_only: bool = False) -> list[dict]:
    groups = config("benchmark-files")["tasks"]
    return [
        row for task, manifest in groups.items() if tasks is None or task in tasks
        for row in manifest["files"]
        if not masks_only or "/mask/" in row["path"]
    ]


def write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".part")
    pending.write_bytes(content)
    pending.replace(path)


def write_json(path: Path, value) -> None:
    write_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
