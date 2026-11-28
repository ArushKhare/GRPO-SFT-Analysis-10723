"""
common.py -- everything that must be identical across base / SFT / GRPO:
model id, LoRA capacity, prompts, decoding defaults, and the reward.
"""

from __future__ import annotations

import json

MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"

# Same adapter capacity for SFT-LoRA and GRPO-LoRA (Sec. 4 of the summary).
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")

MAX_COMPLETION_TOKENS = 1024   # training rollouts AND evaluation
MAX_MODEL_LEN = 4096           # prompt + completion
TRAIN_TEMPERATURE = 0.8

SYSTEM_PROMPT_CALL = (
    "You are a Python coding assistant. Respond with a single Python function "
    "in a ```python code block. Write only the function, no explanation."
)
SYSTEM_PROMPT_STDIO = (
    "You are a Python coding assistant. Write a complete Python program that "
    "reads from standard input and prints the answer to standard output. "
    "Respond with a single ```python code block, no explanation."
)


def messages(task: dict) -> list[dict]:
    system = SYSTEM_PROMPT_STDIO if task["task_type"] == "stdio" else SYSTEM_PROMPT_CALL
    return [{"role": "system", "content": system}, {"role": "user", "content": task["instruction"]}]


def load_jsonl(path: str) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: str, rows) -> None:
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def task_tests(task: dict) -> list[dict]:
    t = task["tests"]
    return json.loads(t) if isinstance(t, str) else t
