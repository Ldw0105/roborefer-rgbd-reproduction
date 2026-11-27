import copy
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
from llava.data.builder import build_dataset

RESULTS = Path(os.environ["R05_RESULTS"])
ATTEMPT = Path(os.environ["R05_ATTEMPT"])
BASE = Path(os.environ["R05_BASE"])
DATASETS = {"train": "sim_align_train", "validation": "sim_align_validation"}
LOCK = json.loads((RESULTS / "run-lock.json").read_text(encoding="utf-8"))
CANDIDATE = os.environ["R06_CANDIDATE"]
CONFIG = LOCK["training_candidates"][CANDIDATE]
MAX_STEPS = CONFIG["max_steps"]
upstream = importlib.import_module("llava.train.train")
register_upstream = datasets_mixture.register_datasets_mixtures
data_module_upstream = upstream.make_supervised_data_module

def save_json(path, value):
    pending = path.with_suffix(path.suffix + ".part")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)

def register_samples():
    register_upstream()
    raw = RESULTS / "data" / "Simulator"
    for split, name in DATASETS.items():
        if name not in datasets_mixture.DATASETS_LEGACY:
            datasets_mixture.add_dataset(datasets_mixture.Dataset(
                dataset_name=name,
                dataset_type="spatialdataset",
                data_path=str(RESULTS / f"{split}.json"),
                image_path=str(raw / "image"),
                depth_path=str(raw / "depth"),
            ))


def make_data_module(tokenizer, data_args, training_args):
    result = data_module_upstream(tokenizer, data_args, training_args)
    result["eval_dataset"] = build_dataset(DATASETS["validation"], copy.copy(data_args), training_args, tokenizer)
    return result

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
        self.validation = []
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
        if ((rules["steps"], rules["batch_size"], rules["gradient_accumulation_steps"]) != (MAX_STEPS, 1, 4)
            or rules["learning_rate"] != CONFIG["learning_rate"]
            or rules["lr_scheduler_type"] != "cosine" or rules["warmup_ratio"] != 0.03 or rules["seed"] != 42):
            raise ValueError(f"Unexpected locked optimization protocol: {rules}")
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
        self.run_validation(0)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in CONFIG["validation_steps"]:
            self.run_validation(state.global_step)

    def run_validation(self, step):
        result = self.trainer.validation_pass(step)
        self.validation.append(result)
        with (ATTEMPT / "validation-losses.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, allow_nan=False) + "\n")
        print(f"R06 {CANDIDATE} validation step {step}: NLL={result['nll']:.7f} ({result['samples']} pairs)", flush=True)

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
        print(f"R06 {CANDIDATE} step {record['step']}/{MAX_STEPS} loss={record['loss']:.4f} lr_used={record['lr_used']:.8g}", flush=True)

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
        checked = {}
        for split, dataset in (("train", self.train_dataset), ("validation", self.eval_dataset)):
            samples = json.loads((RESULTS / f"{split}.json").read_text(encoding="utf-8"))
            if len(samples) != len(dataset) or len(samples) != LOCK["split_counts"][split]:
                raise ValueError(f"Unexpected number of locked {split} samples")
            tokenizer = self.model.tokenizer
            split_report = []
            for i, sample in enumerate(samples):
                batch = self.data_collator([dataset[i]])
                labels = batch["labels"]
                target = labels[labels != IGNORE_INDEX]
                actual = tokenizer.decode(target.tolist(), skip_special_tokens=True)
                expected = re.sub(r"\s+", "", sample["conversations"][1]["value"])
                if target.numel() == 0 or expected not in re.sub(r"\s+", "", actual):
                    raise ValueError(f"Missing token supervision: {split} {sample['id']} ({actual!r})")
                tiles = {name: len(batch["media"][name]) for name in ("image", "depth")}
                if any(not count for count in tiles.values()):
                    raise ValueError(f"Missing RGB-D media: {split} {sample['id']}")
                split_report.append({
                    "id": sample["id"], "target_token_count": target.numel(),
                    "input_token_count": int(batch["input_ids"].shape[1]), "media_tiles": tiles,
                    "decoded_supervision": actual,
                })
            checked[split] = split_report
            print(f"Verified answer supervision and RGB-D media for {len(split_report)} {split} samples", flush=True)
        self.validation_samples = checked["validation"]
        save_json(ATTEMPT / "token-supervision.json", checked)

    def validation_pass(self, step):
        model = self.model
        previous_mode = model.training
        model.eval()
        samples = []
        started = time.perf_counter()
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.inference_mode(), self.compute_loss_context_manager():
                for idx, sample in enumerate(self.validation_samples):
                    batch = self.data_collator([self.eval_dataset[idx]])
                    self.expected_labels = int(batch["labels"].ne(IGNORE_INDEX).sum())
                    self.observed_labels = None
                    if self.expected_labels != sample["target_token_count"]:
                        raise ValueError(f"Changed validation target length for {sample['id']}")
                    # Native eval encoders expect only populated media types.
                    batch["media"] = {name: items for name, items in batch["media"].items() if items}
                    value = float(self.compute_loss(model, self._prepare_inputs(batch)))
                    if self.observed_labels != self.expected_labels or not math.isfinite(value):
                        raise ValueError(f"Invalid post-packing validation loss on {sample['id']}")
                    samples.append({"id": sample["id"], "tokens": self.expected_labels, "nll": value})
        finally:
            self.expected_labels = None
            self.observed_labels = None
            model.train(previous_mode)
        tokens = sum(row["tokens"] for row in samples)
        nll = math.fsum(row["nll"] * row["tokens"] for row in samples) / tokens
        save_json(ATTEMPT / f"validation-step-{step:03}.json", samples)
        return {"step": step, "samples": len(samples), "target_tokens": tokens, "nll": nll,
                "elapsed_s": time.perf_counter() - started}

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
    if (trainer.state.global_step != MAX_STEPS or [row["step"] for row in audit.steps] != list(range(1, MAX_STEPS + 1))
        or trainer.microbatches != 4 * MAX_STEPS):
        raise ValueError("Expected all locked optimization steps and accumulated microbatches")
    if [row["step"] for row in audit.validation] != CONFIG["validation_steps"]:
        raise ValueError("Missing validation measurements for the locked recipe")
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
        "candidate": CANDIDATE, "validation": audit.validation,
        "optimizer_steps": trainer.state.global_step, "training_microbatches": trainer.microbatches, "steps": audit.steps,
        "trainable_numel": sum(param.numel() for param in audit.trainable.values()), "frozen_tensors": len(audit.frozen),
        "changed_projector_values": changed, "projector_tensor_changes": differences,
        "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    save_json(ATTEMPT / "training-audit.json", record)
    print(f"R06 verified {changed} changed depth_projector values; saved {target}", flush=True)
    print(f"R06 peak CUDA allocated {record['peak_cuda_allocated_gib']:.3f} GiB; reserved {record['peak_cuda_reserved_gib']:.3f} GiB", flush=True)

if __name__ == "__main__":
    # Accelerate probes installed DeepSpeed even with its plugin disabled.
    accelerate_model_utils.is_deepspeed_available = lambda: False
    torch.cuda.reset_peak_memory_stats()
    datasets_mixture.register_datasets_mixtures = register_samples
    upstream.make_supervised_data_module = make_data_module
    upstream.LLaVATrainer = AuditedTrainer
    upstream.safe_save_model_for_hf_trainer = save_projector
    runpy.run_module("llava.train.train_mem", run_name="__main__")
