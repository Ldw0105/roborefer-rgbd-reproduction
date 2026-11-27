import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageChops

from depth_anything_v2.dpt import DepthAnythingV2

COUNTS = {"Location": 100, "Placement": 100, "Unseen": 77}
DATA_REVISION = "5cb4c34a36c09962442fc5b76e2e462b75008329"
MODEL_REVISION = "cbbb86a30ce19b5684b7a05155dc7e6cbc7685b9"
MODEL_SHA256 = "a7ea19fa0ed99244e67b624c72b8580b7e9553043245905be58796a608eb9345"
SOURCE_COMMIT = "d97a995ad28376720a4c8beb64915c58ed16c844"
DEVICE = "cuda:0"

def write_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".part")
    pending.write_bytes(content)
    pending.replace(path)

def checkpoint_info(args):
    info = json.loads(args.model_manifest.read_text(encoding="utf-8"))
    if (
        info["repo"] != "depth-anything/Depth-Anything-V2-Large"
        or info["revision"] != MODEL_REVISION
        or info["sha256"] != MODEL_SHA256
        or args.depth_model_path.name != info["filename"]
        or args.depth_model_path.stat().st_size != info["size_bytes"]
    ):
        raise ValueError("Depth checkpoint does not match the pinned manifest")
    with args.depth_model_path.open("rb") as handle:
        digest = sha256_stream(handle)
    if digest != info["sha256"]:
        raise ValueError("Depth checkpoint hash verification failed")
    return info

def sha256_stream(handle):
    digest = hashlib.sha256()
    for chunk in iter(lambda: handle.read(8 * 1024**2), b""):
        digest.update(chunk)
    return digest.hexdigest()

def expected_images(benchmark_dir, dataset_manifest):
    dataset = json.loads(dataset_manifest.read_text(encoding="utf-8"))
    if dataset["repo"] != "BAAI/RefSpatial-Bench" or dataset["revision"] != DATA_REVISION:
        raise ValueError("Unexpected RefSpatial-Bench revision")
    ordered = {}
    by_content = defaultdict(list)
    for task, count in COUNTS.items():
        task_dir = benchmark_dir / task
        task_manifest = dataset["tasks"][task]
        known = {row["path"]: row for row in task_manifest["files"]}
        question_bytes = (task_dir / "question.json").read_bytes()
        verify_bytes(question_bytes, known[f"{task}/question.json"])
        questions = json.loads(question_bytes)
        if len(questions) != count or [q["id"] for q in questions] != task_manifest["question_ids"]:
            raise ValueError(f"Unexpected question count or ordering in {task}")
        expected = []
        names = set()
        for question in questions:
            rgb_rel = Path(task) / question["rgb_path"]
            rgb_path = benchmark_dir / rgb_rel
            png_name = rgb_path.with_suffix(".png").name
            depth_rel = Path(task) / png_name
            if png_name in names:
                raise ValueError(f"Duplicate cache filename: {depth_rel}")
            names.add(png_name)
            rgb_bytes = rgb_path.read_bytes()
            rgb_hash = verify_bytes(rgb_bytes, known[rgb_rel.as_posix()])
            with Image.open(rgb_path) as image:
                size = list(image.size)
            entry = {
                "question_id": question["id"], "rgb_path": rgb_rel.as_posix(),
                "depth_path": depth_rel.as_posix(), "size_wh": size, "rgb_sha256": rgb_hash,
            }
            expected.append(entry)
            by_content[rgb_hash].append(entry)
        ordered[task] = expected
    return ordered, by_content

def verify_bytes(data, entry):
    digest = hashlib.sha256(data).hexdigest()
    if len(data) != entry["bytes"]:
        raise ValueError(f"Benchmark file length differs: {entry['path']}")
    if entry["sha256"] is not None:
        if digest != entry["sha256"]:
            raise ValueError(f"Benchmark SHA-256 differs: {entry['path']}")
    else:
        git_blob = hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()
        if git_blob != entry["git_blob"]:
            raise ValueError(f"Benchmark Git blob differs: {entry['path']}")
    return digest

def predict_png(model, rgb_path, input_size, size):
    image = cv2.imread(str(rgb_path))
    if image is None or list(image.shape[:2][::-1]) != size:
        raise ValueError(f"OpenCV RGB shape differs for {rgb_path}")
    with torch.inference_mode():
        depth = model.infer_image(image, input_size, device=DEVICE)
    if depth.shape != (size[1], size[0]) or not np.isfinite(depth).all():
        raise ValueError(f"Unexpected depth dimensions or non-finite values for {rgb_path}")
    low, high = depth.min(), depth.max()
    constant = bool(low == high)
    if constant:
        grayscale = np.zeros(depth.shape, dtype=np.uint8)
    else:
        grayscale = ((depth - low) / (high - low) * 255.0).astype(np.uint8)
    pixels = np.repeat(grayscale[..., np.newaxis], 3, axis=-1)
    ok, png = cv2.imencode(".png", pixels)
    if not ok:
        raise RuntimeError(f"Cannot encode depth PNG for {rgb_path}")
    return png.tobytes(), {"constant": constant, "min_relative": float(low), "max_relative": float(high)}

def verify_cache(root, expected, records):
    if set(records) != set(expected):
        raise ValueError("Unexpected cache tasks")
    by_content = {}
    for task, group in expected.items():
        actual_names = {path.name for path in (root / task).glob("*.png")}
        expected_names = {Path(row["depth_path"]).name for row in group}
        if actual_names != expected_names or len(records[task]) != len(group):
            raise ValueError(f"Cache filename or count mismatch for {task}")
        for original, record in zip(group, records[task]):
            if any(record[key] != val for key, val in original.items()):
                raise ValueError(f"Cache provenance differs for {original['depth_path']}")
            target = root / original["depth_path"]
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if digest != record["depth_sha256"]:
                raise ValueError(f"Depth SHA-256 differs for {target}")
            old_hash = by_content.setdefault(original["rgb_sha256"], digest)
            if old_hash != digest:
                raise ValueError(f"Identical RGB inputs have different depths: {target}")
            with Image.open(target) as image:
                image.load()
                if image.format != "PNG" or image.mode != "RGB" or list(image.size) != original["size_wh"]:
                    raise ValueError(f"Depth PNG mode or resolution differs for {target}")
                r, g, b = image.split()
                if ImageChops.difference(r, g).getbbox() or ImageChops.difference(r, b).getbbox():
                    raise ValueError(f"Depth PNG channels do not match for {target}")
        print(f"{task}: {len(group)}/{COUNTS[task]} depth PNGs verified by name, resolution, and hash", flush=True)

def main():
    parser = argparse.ArgumentParser(description="Generate and verify the fixed relative depth cache for R04")
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--depth-model-path", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, required=True)
    parser.add_argument("--input-size", type=int, default=518)
    args = parser.parse_args()

    checkpoint = checkpoint_info(args)
    ordered, by_content = expected_images(args.benchmark_dir, args.dataset_manifest)
    config = {
        "dataset_revision": DATA_REVISION, "source_commit": SOURCE_COMMIT, "checkpoint": checkpoint,
        "encoder": "vitl", "input_size": args.input_size, "inference_dtype": "float32",
        "normalization": "per-image min-max to uint8; grayscale repeated in three channels; zero for constant relative depth",
        "unique_rgb_content_count": len(by_content),
    }
    if args.manifest_out.exists():
        saved = json.loads(args.manifest_out.read_text(encoding="utf-8"))
        if saved["configuration"] != config:
            raise ValueError("Existing depth manifest belongs to a different configuration")
        verify_cache(args.output_dir, ordered, saved["tasks"])
        return

    print(f"Generating {len(by_content)} distinct Depth Anything V2 Large maps for {sum(COUNTS.values())} RGB paths", flush=True)
    started = time.perf_counter()
    model = DepthAnythingV2(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])
    model.load_state_dict(torch.load(args.depth_model_path, map_location="cpu", weights_only=True))
    model = model.to(DEVICE).eval()
    maps = {}
    for index, members in enumerate(by_content.values(), start=1):
        exemplar = members[0]
        png, raw = predict_png(model, args.benchmark_dir / exemplar["rgb_path"], args.input_size, exemplar["size_wh"])
        digest = hashlib.sha256(png).hexdigest()
        for row in members:
            write_atomic(args.output_dir / row["depth_path"], png)
            maps[row["depth_path"]] = {**row, **raw, "depth_sha256": digest}
        if raw["constant"]:
            print(f"Constant relative depth for {exemplar['rgb_path']}; wrote zeros", flush=True)
        if index == 1 or index % 10 == 0 or index == len(by_content):
            print(f"Depth content {index}/{len(by_content)} generated", flush=True)

    records = {task: [maps[row["depth_path"]] for row in rows] for task, rows in ordered.items()}
    verify_cache(args.output_dir, ordered, records)
    result = {
        "configuration": config, "tasks": records,
        "constant_depth_count": sum(row["constant"] for group in records.values() for row in group),
        "peak_torch_cuda_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "elapsed_s": time.perf_counter() - started,
    }
    write_atomic(args.manifest_out, (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode())
    print(f"Cache verified, CUDA peak reservation {result['peak_torch_cuda_reserved_gib']:.2f} GiB", flush=True)

if __name__ == "__main__":
    main()
