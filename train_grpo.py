"""
train_grpo.py -- GRPO-LoRA on the leakage-free APPS train split (TRL GRPOTrainer).

Conditions (Table 2 of the summary):
  --reward fractional            fraction of tests passed (default)
  --reward binary                1.0 only if every test passes
  --probe-file probe.jsonl       difficulty filter: keep prompts whose base-model
                                 group (k=8, T=0.8) had non-zero reward variance

Checkpoints are saved at 5 evenly spaced points; the checkpoint used for test
evaluation is chosen later by greedy validation mean-test-fraction (the same
criterion SFT uses), never by test performance.

Usage (local wiring check, tiny model, toy tasks):
  python train_grpo.py --smoke
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import common
import tools

TOY_TASKS = [
    {"task_id": "toy-add", "task_type": "call", "func_name": "add", "difficulty": "introductory",
     "instruction": "Write a function `add(a, b)` that returns the sum of a and b.",
     "tests": json.dumps([{"args": [1, 2], "expected": 3}, {"args": [-4, 4], "expected": 0}])},
    {"task_id": "toy-rev", "task_type": "call", "func_name": "reverse", "difficulty": "introductory",
     "instruction": "Write a function `reverse(s)` that returns the string s reversed.",
     "tests": json.dumps([{"args": ["abc"], "expected": "cba"}, {"args": [""], "expected": ""}])},
    {"task_id": "toy-sum", "task_type": "stdio", "func_name": None, "difficulty": "introductory",
     "instruction": "Read an integer n and then n integers on the next line; print their sum.",
     "tests": json.dumps([{"stdin": "3\n1 2 3\n", "expected_stdout": "6"}])},
    {"task_id": "toy-even", "task_type": "call", "func_name": "is_even", "difficulty": "introductory",
     "instruction": "Write a function `is_even(n)` that returns True if n is even.",
     "tests": json.dumps([{"args": [2], "expected": True}, {"args": [3], "expected": False}])},
]


def load_tasks(data_path, probe_file=None, max_prompts=None):
    tasks = common.load_jsonl(data_path) if data_path else TOY_TASKS
    if probe_file:
        keep = {r["task_id"] for r in common.load_jsonl(probe_file) if r["mixed_fractional"]}
        before = len(tasks)
        tasks = [t for t in tasks if t["task_id"] in keep]
        print(f"difficulty filter: kept {len(tasks)}/{before} prompts with mixed base rewards")
    if max_prompts:
        tasks = tasks[:max_prompts]
    return tasks


def to_dataset(tasks):
    from datasets import Dataset

    return Dataset.from_list([{
        "prompt": common.messages(t),
        "task_type": t["task_type"],
        "func_name": t["func_name"] or "",
        "tests": t["tests"] if isinstance(t["tests"], str) else json.dumps(t["tests"]),
    } for t in tasks])


def make_reward(kind: str, workers: int | None = None):
    def _text(c):
        return c if isinstance(c, str) else "".join(m.get("content", "") for m in c)

    def reward(completions, task_type, func_name, tests, **_):
        items = [(_text(c), tt, fn or None, json.loads(ts))
                 for c, tt, fn, ts in zip(completions, task_type, func_name, tests)]
        scored = tools.score_many(items, workers=workers)
        if kind == "binary":
            return [1.0 if s["strict"] else 0.0 for s in scored]
        return [s["pass_frac"] for s in scored]

    reward.__name__ = f"reward_{kind}"
    return reward


def train(data_path=None, output_dir="runs/grpo", reward="fractional", probe_file=None,
          max_prompts=3000, prompts_per_step=4, learning_rate=1e-5, beta=0.04, seed=42,
          smoke=False, resume=False, report_to="none", model_name=None):
    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    cuda = torch.cuda.is_available()
    if cuda:
        # TRL 1.7.1 builds the colocated vLLM engine with seed=process_index (0),
        # so every training seed would share one rollout-sampling stream. Make
        # the rollout RNG follow the training seed.
        import trl.generation.vllm_generation as _vg

        _orig_llm = _vg.LLM
        _vg.LLM = lambda *a, **kw: _orig_llm(*a, **{**kw, "seed": seed})
    model_name = model_name or (common.MODEL_NAME if not smoke else "Qwen/Qwen2.5-Coder-0.5B-Instruct")
    tasks = load_tasks(data_path, probe_file, max_prompts)
    ds = to_dataset(tasks)

    G = 2 if smoke and not cuda else 8
    pps = 2 if smoke and not cuda else prompts_per_step
    accum = 4 if pps >= 4 else pps
    per_device = (G * pps) // accum
    total_steps = math.ceil(len(tasks) / pps) if not smoke else 2
    save_steps = max(1, total_steps // 5)

    cfg = GRPOConfig(
        output_dir=output_dir, seed=seed, data_seed=seed,
        num_generations=G, per_device_train_batch_size=per_device, gradient_accumulation_steps=accum,
        max_steps=total_steps, learning_rate=learning_rate, lr_scheduler_type="constant_with_warmup",
        warmup_steps=min(10, total_steps // 10), beta=beta, loss_type="grpo", scale_rewards="group",
        temperature=common.TRAIN_TEMPERATURE, top_p=1.0,
        max_completion_length=(128 if smoke else common.MAX_COMPLETION_TOKENS),
        bf16=cuda, gradient_checkpointing=cuda, gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=cuda, vllm_mode="colocate", vllm_gpu_memory_utilization=0.45,
        vllm_max_model_length=common.MAX_MODEL_LEN,
        save_steps=save_steps, save_total_limit=None, logging_steps=1,
        report_to=report_to, run_name=os.path.basename(output_dir.rstrip("/")),
    )
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16 if cuda else torch.float32, low_cpu_mem_usage=True)
    trainer = GRPOTrainer(model=model, processing_class=tok, reward_funcs=make_reward(reward),
                          args=cfg, train_dataset=ds, peft_config=LoraConfig(**common.LORA))
    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_model(output_dir)
    info = {"condition": {"reward": reward, "probe_file": probe_file, "seed": seed,
                          "learning_rate": learning_rate, "beta": beta},
            "n_prompts": len(tasks), "prompts_per_step": pps, "num_generations": G,
            "total_steps": total_steps, "save_steps": save_steps, "train_wall_s": time.time() - t0,
            "vllm_rollout_seed": seed if cuda else None, "resumed": bool(resume),
            "gpu": torch.cuda.get_device_name(0) if cuda else "cpu", "model": model_name}
    with open(os.path.join(output_dir, "run_info.json"), "w") as fh:
        json.dump(info, fh, indent=2)
    # log_history (reward, kl, entropy, frac_reward_zero_std, lengths) for analysis
    with open(os.path.join(output_dir, "log_history.json"), "w") as fh:
        json.dump(trainer.state.log_history, fh, indent=1)
    print(json.dumps(info, indent=2))
    return output_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--output-dir", default="runs/grpo")
    ap.add_argument("--reward", choices=["fractional", "binary"], default="fractional")
    ap.add_argument("--probe-file", default=None)
    ap.add_argument("--max-prompts", type=int, default=3000)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    train(a.data, a.output_dir, a.reward, a.probe_file, a.max_prompts, a.prompts_per_step,
          a.lr, seed=a.seed, smoke=a.smoke)
