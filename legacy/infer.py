"""
infer.py

Run the trained GRPO agent locally: base model + LoRA adapter, single prompt
in, generated code out. For training itself see main.py; this is just for
trying out (or batch-evaluating) a checkpoint you've pulled from Modal.

Usage:
    python infer.py "Write a function `add(a, b)` that returns a + b."
    python infer.py --task-type stdio "Read two ints from stdin, print their sum."
    python infer.py --adapter grpo_qwen2p5_coder_7b/checkpoint-2950 "..."
    python infer.py --eval eval_tasks.jsonl              # batch pass-rate over a corpus

Runs on MPS if available (Apple Silicon), else CPU -- both slow for a 7B
model compared to the H100 it trained on, so expect tens of seconds per
completion. bf16 everywhere to keep memory down.
"""

import argparse
import json

from dotenv import load_dotenv

load_dotenv()

import main  # reuses SYSTEM_PROMPT_CALL/STDIO, _extract_code
import tools


def load(adapter_dir: str, base_model: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    model = AutoModelForCausalLM.from_pretrained(
        base_model, dtype=torch.bfloat16, low_cpu_mem_usage=True
    )
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.to(device)
    model.eval()
    return tokenizer, model, device


def generate(tokenizer, model, device, system: str, instruction: str, max_new_tokens: int = 512) -> str:
    import torch

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": instruction},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        out = model.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.8,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True)


def run_eval(tokenizer, model, device, data_path: str) -> None:
    rows = [json.loads(line) for line in open(data_path)]
    passed_total = 0
    for i, row in enumerate(rows, 1):
        system = main.SYSTEM_PROMPT_STDIO if row["task_type"] == "stdio" else main.SYSTEM_PROMPT_CALL
        text = generate(tokenizer, model, device, system, row["instruction"])
        code = main._extract_code(text)
        tests = json.loads(row["tests"])
        try:
            out = tools.run_task(code, row["task_type"], row["func_name"] or None, tests, timeout_s=5.0)
            rate = sum(r["passed"] for r in out["results"]) / len(out["results"]) if out["results"] else 0.0
        except Exception:
            rate = 0.0
        passed_total += rate
        print(f"[{i}/{len(rows)}] pass-rate {rate:.0%}  {row['instruction'][:70]}")
    print(f"\nOverall pass-rate: {passed_total / len(rows):.1%} over {len(rows)} tasks")


def main_cli() -> None:
    parser = argparse.ArgumentParser(description="Run the GRPO-trained agent locally")
    parser.add_argument("instruction", nargs="?", help="coding task to solve")
    parser.add_argument("--adapter", default="grpo_qwen2p5_coder_7b", help="path to the LoRA adapter dir")
    parser.add_argument("--base-model", default=None, help="override base model id (default: from llm.py)")
    parser.add_argument("--task-type", choices=["call", "stdio"], default="call")
    parser.add_argument("--eval", default=None, help="JSONL corpus to batch pass-rate over instead of one prompt")
    args = parser.parse_args()

    import llm

    tokenizer, model, device = load(args.adapter, args.base_model or llm.MODEL_NAME)

    if args.eval:
        run_eval(tokenizer, model, device, args.eval)
        return

    if not args.instruction:
        parser.error("provide an instruction, or use --eval <file.jsonl>")

    system = main.SYSTEM_PROMPT_STDIO if args.task_type == "stdio" else main.SYSTEM_PROMPT_CALL
    text = generate(tokenizer, model, device, system, args.instruction)
    print(text)


if __name__ == "__main__":
    main_cli()
