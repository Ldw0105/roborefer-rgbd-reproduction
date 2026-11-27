import json
import os
import time
from pathlib import Path

import llava
import torch
from llava import conversation as clib
from llava.media import Depth, Image
from safetensors.torch import load_file

checkpoint = os.environ.get("ROBO_CKPT", "weights/RoboRefer-2B-SFT")
projector_weights = os.environ.get("ROBO_PROJECTOR")
run_id = os.environ["ROBO_RUN"]
limit = int(os.environ.get("ROBO_LIMIT", "0"))
tasks = os.environ.get("ROBO_TASKS", "Location,Placement,Unseen").split(",")
depth_cache = os.environ.get("ROBO_DEPTH_ROOT")

torch.manual_seed(42)
model = llava.load(checkpoint)
if projector_weights:
    state = load_file(projector_weights, device="cpu")
    model.get_depth_projector().load_state_dict(state, strict=True)
model.eval()
clib.default_conversation = clib.conv_templates["auto"].copy()
generation = model.default_generation_config
generation.do_sample = False
generation.max_new_tokens = 128

output_dir = Path("Evaluation/outputs") / run_id
output_dir.mkdir(parents=True, exist_ok=True)
for task in tasks:
    task_dir = Path("Evaluation/RefSpatial-Bench") / task
    questions = json.loads((task_dir / "question.json").read_text(encoding="utf-8"))
    selected = questions[:limit] if limit else questions
    with (output_dir / f"{task}.jsonl").open("x", encoding="utf-8") as output:
        for row in selected:
            started = time.perf_counter()
            inputs = [Image(str(task_dir / row["rgb_path"]))]
            if depth_cache:
                depth_name = Path(row["rgb_path"]).with_suffix(".png").name
                depth_path = Path(depth_cache) / task / depth_name
                inputs.append(Depth(str(depth_path)))
            inputs.append(f'{row["prompt"]} {row["suffix"]}')
            with torch.inference_mode():
                answer = model.generate_content(inputs, generation_config=generation)
            result = {
                "question_id": row["id"],
                "rgb_path": row["rgb_path"],
                "mask_path": row["mask_path"],
                "category": row["category"],
                "step": row["step"],
                "text": answer,
                "latency_s": time.perf_counter() - started,
            }
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
print(f"Peak CUDA reservation: {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")
