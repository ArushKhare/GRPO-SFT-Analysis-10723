"""
train_sft.py -- parameter-matched SFT-LoRA control.

Same backbone, train prompts, prompt template, LoRA config (r=16, alpha=32,
dropout 0.05, q/k/v/o) as GRPO. Targets are the verified APPS reference
solutions wrapped in the same ```python block the reward parser expects.
Loss is on completion tokens only. One checkpoint per epoch; the checkpoint
evaluated on test is chosen by greedy validation mean-test-fraction.

Usage (local wiring check): python train_sft.py --smoke
"""

from __future__ import annotations

import argparse
import json
import os
import time

import common


def to_dataset(rows):
    from datasets import Dataset

    return Dataset.from_list([{
        "prompt": common.messages(r),
        "completion": [{"role": "assistant", "content": f"```python\n{r['reference'].strip()}\n```"}],
    } for r in rows])


def train(data_path=None, output_dir="runs/sft", epochs=2, learning_rate=1e-4, seed=42,
          smoke=False, report_to="none", resume=False):
    import torch
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    cuda = torch.cuda.is_available()
    if smoke:
        rows = [{"task_type": "call", "instruction": "Write `add(a, b)` returning a + b.",
                 "reference": "def add(a, b):\n    return a + b"}] * 8
        model_name = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    else:
        rows = common.load_jsonl(data_path)
        model_name = common.MODEL_NAME
    ds = to_dataset(rows)
    cfg = SFTConfig(
        output_dir=output_dir, seed=seed, data_seed=seed, num_train_epochs=1 if smoke else epochs,
        # Batch 1 x 16 accumulation (effective 16), i.e. no padding: padded bf16
        # batches with SDPA attention produced NaN gradients at step 5 on H100.
        max_steps=2 if smoke else -1, per_device_train_batch_size=1,
        gradient_accumulation_steps=16 if cuda else 1, learning_rate=learning_rate,
        lr_scheduler_type="cosine", warmup_ratio=0.03, bf16=cuda, gradient_checkpointing=cuda,
        gradient_checkpointing_kwargs={"use_reentrant": False}, max_length=common.MAX_MODEL_LEN,
        completion_only_loss=True, save_strategy="epoch", save_total_limit=None,
        logging_steps=1 if smoke else 10, report_to=report_to,
        model_init_kwargs={"dtype": torch.bfloat16 if cuda else torch.float32},
    )
    trainer = SFTTrainer(model=model_name, args=cfg, train_dataset=ds,
                         peft_config=LoraConfig(**common.LORA))
    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_model(output_dir)
    info = {"n_examples": len(rows), "epochs": epochs, "learning_rate": learning_rate, "seed": seed,
            "per_device_batch": 1, "grad_accum": 16, "resumed": bool(resume),
            "train_wall_s": time.time() - t0, "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
            "model": model_name}
    with open(os.path.join(output_dir, "run_info.json"), "w") as fh:
        json.dump(info, fh, indent=2)
    with open(os.path.join(output_dir, "log_history.json"), "w") as fh:
        json.dump(trainer.state.log_history, fh, indent=1)
    print(json.dumps(info, indent=2))
    return output_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--output-dir", default="runs/sft")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    train(a.data, a.output_dir, a.epochs, a.lr, smoke=a.smoke)
