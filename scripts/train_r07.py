import copy
import json
import os
import runpy
from pathlib import Path

import torch
from torch.utils.data import Dataset

import train_r06 as native

ARM = os.environ["R07_ARM"]
ROOT = native.RESULTS.resolve()
TRY = native.ATTEMPT
SOURCE = ROOT.parent / "align-main-seed42" / "data" / "Simulator"
TRAINING = json.loads((ROOT / "train.json").read_text(encoding="utf-8"))
PERTURBED = set(native.LOCK["train_perturbed_ids"])
INDEX = "_r07_sample_index"

if ARM not in native.LOCK["training_arms"] or native.MAX_STEPS != 50:
    raise ValueError("Invalid locked R07 training arm or budget")

class IndexedExamples(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = dict(self.dataset[index])
        item[INDEX] = index
        return item

class IndexedCollator:
    def __init__(self, collate):
        self.collate = collate

    def __call__(self, instances):
        if INDEX not in instances[0]:
            return self.collate(instances)
        rows = [dict(item) for item in instances]
        indices = [item.pop(INDEX) for item in rows]
        batch = self.collate(rows)
        batch[INDEX] = torch.tensor(indices, dtype=torch.int64)
        return batch

def register():
    native.register_upstream()
    for split, name in native.DATASETS.items():
        depth = ROOT / "train-depth-mixed" if split == "train" and ARM == "noise-trained" else SOURCE / "depth"
        if name in native.datasets_mixture.DATASETS_LEGACY:
            raise ValueError(f"R07 dataset already registered: {name}")
        native.datasets_mixture.add_dataset(native.datasets_mixture.Dataset(
            dataset_name=name, dataset_type="spatialdataset", data_path=str(ROOT / f"{split}.json"),
            image_path=str(SOURCE / "image"), depth_path=str(depth),
        ))

def make_data_module(tokenizer, data_args, training_args):
    module = native.data_module_upstream(tokenizer, data_args, training_args)
    module["eval_dataset"] = native.build_dataset(
        native.DATASETS["validation"], copy.copy(data_args), training_args, tokenizer,
    )
    module["train_dataset"] = IndexedExamples(module["train_dataset"])
    module["data_collator"] = IndexedCollator(module["data_collator"])
    return module

class R07Trainer(native.AuditedTrainer):
    def __init__(self, *args, **kwargs):
        self.samples_seen = []
        super().__init__(*args, **kwargs)

    def training_step(self, model, inputs, num_items_in_batch=None):
        indices = inputs.pop(INDEX).tolist()
        if len(indices) != 1:
            raise ValueError("R07 expects a single sample at each microbatch")
        index = indices[0]
        ident = TRAINING[index]["id"]
        result = super().training_step(model, inputs, num_items_in_batch)
        self.samples_seen.append({
            "microbatch": self.microbatches, "index": index, "image_id": ident,
            "depth_perturbed": ARM == "noise-trained" and ident in PERTURBED,
        })
        return result

def save(trainer, output_dir):
    rows = trainer.samples_seen
    if [row["microbatch"] for row in rows] != list(range(1, 201)) or len({row["image_id"] for row in rows}) != 200:
        raise ValueError("R07 did not process 200 unique expected microbatches")
    perturbed_count = sum(row["depth_perturbed"] for row in rows)
    if (ARM == "clean-trained" and perturbed_count != 0) or (ARM == "noise-trained" and not 0 < perturbed_count < 200):
        raise ValueError("Observed depth training exposure violates the protocol")
    native.save_projector(trainer, output_dir)
    native.save_json(TRY / "sample-order.json", {
        "arm": ARM, "perturbed_microbatches": perturbed_count, "microbatches": rows,
    })
    print(f"R07 {ARM}: recorded {len(rows)} trained sample IDs of which {perturbed_count} used perturbed depth", flush=True)

if __name__ == "__main__":
    native.accelerate_model_utils.is_deepspeed_available = lambda: False
    torch.cuda.reset_peak_memory_stats()
    native.datasets_mixture.register_datasets_mixtures = register
    native.upstream.make_supervised_data_module = make_data_module
    native.upstream.LLaVATrainer = R07Trainer
    native.upstream.safe_save_model_for_hf_trainer = save
    runpy.run_module("llava.train.train_mem", run_name="__main__")
