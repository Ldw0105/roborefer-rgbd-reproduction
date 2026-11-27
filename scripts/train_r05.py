import importlib
import json
import math
import os
import re
import runpy
import time
from pathlib import Path

import accelerate.utils.other as accelerate_model_utils
import torch
from safetensors.torch import load_file, save_file
from transformers import TrainerCallback

from llava.constants import IGNORE_INDEX
from llava.data import datasets_mixture

RESULTS = Path(os.environ["R05_RESULTS"])
ATTEMPT = Path(os.environ["R05_ATTEMPT"])
BASE = Path(os.environ["R05_BASE"])
DATASET = "sim_align_smoke"
upstream = importlib.import_module("llava.train.train")
register_upstream = datasets_mixture.register_datasets_mixtures

def save_json(path, value):
    pending = path.with_suffix(path.suffix + ".part")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)

def register_samples():
    register_upstream()
    if DATASET not in datasets_mixture.DATASETS_LEGACY:
        raw = RESULTS / "data" / "Simulator"
        datasets_mixture.add_dataset(datasets_mixture.Dataset(
            dataset_name=DATASET,
            dataset_type="spatialdataset",
            data_path=str(RESULTS / "smoke.json"),
            image_path=str(raw / "image"),
            depth_path=str(raw / "depth"),
        ))

def trainable_parameters(model):
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    if not trainable or any(not name.startswith("depth_projector.") for name in trainable):
        raise ValueError(f"Unintended trainable parameter set: {list(trainable)}")
    return trainable

class RunAudit(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer
        self.optimizer_steps = []
        self.steps = []
        self.started_at = time.perf_counter()

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        optimizer = self.trainer.optimizer
        self.trainable = trainable_parameters(model)
        self.frozen = {name: param._version for name, param in model.named_parameters() if not param.requires_grad}
        if {id(p) for group in optimizer.param_groups for p in group["params"]} != {id(p) for p in self.trainable.values()}:
            raise ValueError("Optimizer parameters differ from depth_projector")
        projector = model.get_depth_projector()
        self.initial = {name: tensor.cpu().clone() for name, tensor in projector.state_dict().items()}
        base = load_file(BASE / "depth_projector" / "model.safetensors")
        if set(base) != set(self.initial) or any(
            not torch.equal(self.initial[name], value.to(dtype=self.initial[name].dtype)) for name, value in base.items()
        ):
            raise ValueError("Initial trainable projector differs from the pinned SFT projector")
        rules = {
            "steps": args.max_steps, "batch_size": args.per_device_train_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps, "bf16": args.bf16,
            "gradient_checkpointing": args.gradient_checkpointing, "learning_rate": args.learning_rate,
            "warmup_ratio": args.warmup_ratio, "max_grad_norm": args.max_grad_norm,
            "lr_scheduler_type": args.lr_scheduler_type.value, "seed": args.seed,
        }
        if (rules["steps"], rules["batch_size"], rules["gradient_accumulation_steps"]) != (5, 1, 4):
            raise ValueError(f"Unexpected optimization protocol: {rules}")
        if not args.bf16 or not args.gradient_checkpointing or not model.is_gradient_checkpointing:
            raise ValueError("The requested precision or model gradient checkpointing is inactive")
        save_json(ATTEMPT / "trainable-parameters.json", {
            "training_arguments": rules,
            "trainable_parameters": {name: {"numel": p.numel(), "dtype": str(p.dtype)} for name, p in self.trainable.items()},
            "trainable_numel": sum(p.numel() for p in self.trainable.values()),
            "frozen_tensors": len(self.frozen),
            "initial_projector_matches_sft": True,
        })
        print(f"Verified {len(self.trainable)} trainable depth_projector tensors and {len(self.frozen)} frozen parameter tensors", flush=True)

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        optimizer = self.trainer.optimizer
        gradients = [p.grad.detach() for p in self.trainable.values() if p.grad is not None]
        if not gradients or any(not torch.isfinite(grad).all().item() for grad in gradients):
            raise ValueError("Depth projector gradient is missing or non-finite")
        if any(param.grad is not None for param in model.parameters() if not param.requires_grad):
            raise ValueError("Frozen parameter has a gradient")
        norm = math.sqrt(sum(float(grad.float().norm()) ** 2 for grad in gradients))
        if not math.isfinite(norm) or norm == 0:
            raise ValueError("Depth projector gradient norm is zero or non-finite")
        step_number = state.global_step + 1
        if self.trainer.microbatches != step_number * args.gradient_accumulation_steps:
            raise ValueError("Actual number of gradient accumulation microbatches differs")
        self.optimizer_steps.append({
            "step": step_number, "lr_used": optimizer.param_groups[0]["lr"],
            "projector_grad_norm_after_clip": norm, "microbatches": self.trainer.microbatches,
        })

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        if self.optimizer_steps[-1]["step"] != state.global_step:
            raise ValueError("Loss was logged out of order")
        if not math.isfinite(logs["loss"]):
            raise ValueError(f"Non-finite step loss: {logs['loss']}")
        record = {
            **self.optimizer_steps[-1], "loss": logs["loss"],
            "grad_norm": None if logs.get("grad_norm") is None else float(logs["grad_norm"]),
            "elapsed_s": time.perf_counter() - self.started_at,
        }
        self.steps.append(record)
        with (ATTEMPT / "step-losses.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, allow_nan=False) + "\n")
        print(f"R05 step {record['step']}/5 loss={record['loss']:.4f} lr_used={record['lr_used']:.8g}", flush=True)

class AuditedTrainer(upstream.LLaVATrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.microbatches = 0
        self.expected_labels = None
        self.observed_labels = None
        self.audit = RunAudit(self)
        self.check_samples()
        self.model.get_llm().register_forward_pre_hook(self.observe_labels, with_kwargs=True)
        self.add_callback(self.audit)

    def log(self, logs, start_time=None):
        # Transformers 4.49 passes a start time to the legacy RoboRefer logger.
        return super().log(logs)

    def check_samples(self):
        samples = json.loads((RESULTS / "smoke.json").read_text(encoding="utf-8"))
        if len(samples) != len(self.train_dataset) or len(samples) != 24:
            raise ValueError("The trainer must see the 24 selected Simulator pairs")
        checked = []
        tokenizer = self.model.tokenizer
        for i, sample in enumerate(samples):
            instance = self.train_dataset[i]
            batch = self.data_collator([instance])
            labels = batch["labels"]
            target = labels[labels != IGNORE_INDEX]
            actual = tokenizer.decode(target.tolist(), skip_special_tokens=True)
            expected = sample["conversations"][1]["value"]
            compact = re.sub(r"\s+", "", expected)
            if target.numel() == 0 or compact not in re.sub(r"\s+", "", actual):
                raise ValueError(f"Answer missing or truncated during tokenization: {sample['id']} ({actual!r})")
            observed = {name: len(batch["media"][name]) for name in ("image", "depth")}
            if any(not count for count in observed.values()):
                raise ValueError(f"Missing RGB or depth media for {sample['id']}")
            checked.append({
                "id": sample["id"], "target_token_count": target.numel(),
                "input_token_count": int(batch["input_ids"].shape[1]), "media_tiles": observed,
                "decoded_supervision": actual,
            })
        save_json(ATTEMPT / "token-supervision.json", checked)
        print(f"Verified complete answer supervision and RGB-D media for {len(checked)} samples", flush=True)

    def observe_labels(self, module, args, kwargs):
        if self.expected_labels is not None:
            labels = kwargs.get("labels")
            if labels is None:
                raise ValueError("Language model did not receive training labels")
            self.observed_labels = int(labels.ne(IGNORE_INDEX).sum())
            if self.observed_labels != self.expected_labels:
                raise ValueError("The language model received a truncated supervised answer")

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        result = super().compute_loss(
            model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch,
        )
        loss = result[0] if return_outputs else result
        if not torch.isfinite(loss).all().item():
            raise ValueError(f"Non-finite training loss on microbatch {self.microbatches + 1}")
        return result

    def training_step(self, model, inputs, num_items_in_batch=None):
        self.expected_labels = int(inputs["labels"].ne(IGNORE_INDEX).sum())
        self.observed_labels = None
        loss = super().training_step(model, inputs, num_items_in_batch)
        if self.observed_labels != self.expected_labels or not self.expected_labels:
            raise ValueError("A training microbatch lost its supervised labels")
        self.expected_labels = None
        self.microbatches += 1
        return loss

def save_projector(trainer, output_dir):
    audit = trainer.audit
    model = trainer.model
    if trainer.state.global_step != 5 or [row["step"] for row in audit.steps] != list(range(1, 6)) or trainer.microbatches != 20:
        raise ValueError("Expected all five optimizer steps and 20 microbatches")
    current_frozen = {name: param._version for name, param in model.named_parameters() if not param.requires_grad}
    if current_frozen != audit.frozen:
        raise ValueError("A frozen parameter was modified in-place during training")
    trainable_parameters(model)
    state = {name: tensor.detach().cpu().contiguous() for name, tensor in model.get_depth_projector().state_dict().items()}
    differences = {}
    for name, tensor in state.items():
        norm = tensor.float() - audit.initial[name].float()
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"Non-finite final parameter: {name}")
        differences[name] = {"changed_values": int(torch.count_nonzero(norm)), "max_abs_delta": float(norm.abs().max())}
    changed = sum(row["changed_values"] for row in differences.values())
    if not changed:
        raise ValueError("The final depth projector is identical to its initial state")
    target = ATTEMPT / "projector.safetensors"
    pending = target.with_suffix(".safetensors.part")
    save_file(state, str(pending), metadata={"format": "pt"})
    pending.replace(target)
    torch.cuda.synchronize()
    record = {
        "optimizer_steps": trainer.state.global_step, "training_microbatches": trainer.microbatches, "steps": audit.steps,
        "trainable_numel": sum(param.numel() for param in audit.trainable.values()), "frozen_tensors": len(audit.frozen),
        "changed_projector_values": changed, "projector_tensor_changes": differences,
        "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    save_json(ATTEMPT / "training-audit.json", record)
    print(f"R05 verified {changed} changed depth_projector values; saved {target}", flush=True)
    print(f"R05 peak CUDA allocated {record['peak_cuda_allocated_gib']:.3f} GiB; reserved {record['peak_cuda_reserved_gib']:.3f} GiB", flush=True)

if __name__ == "__main__":
    # Accelerate probes installed DeepSpeed even with its plugin disabled.
    accelerate_model_utils.is_deepspeed_available = lambda: False
    torch.cuda.reset_peak_memory_stats()
    datasets_mixture.register_datasets_mixtures = register_samples
    upstream.LLaVATrainer = AuditedTrainer
    upstream.safe_save_model_for_hf_trainer = save_projector
    runpy.run_module("llava.train.train_mem", run_name="__main__")
