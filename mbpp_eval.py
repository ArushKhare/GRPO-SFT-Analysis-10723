"""
mbpp_eval.py -- MBPP+ replication with the official EvalPlus protocol.

Held out: MBPP+ is never used for training, selection, or tuning.

generation (GPU): EvalPlus "instruct" chat prompt + assistant prefill, greedy,
                  identical to `evalplus.codegen --greedy` for chat models.
scoring   (CPU):  evalplus.sanitize + evalplus.evaluate (base and plus tests).

Published target: Qwen2.5-Coder-7B-Instruct MBPP+ pass@1 = 71.7 (Hui et al., 2024).
"""

from __future__ import annotations

import json
import os

import common

INSTRUCTION_PREFIX = ("Please provide a self-contained Python script that solves the following "
                      "problem in a markdown code block:")
RESPONSE_PREFIX = ("Below is a Python script with a self-contained function that solves the "
                   "problem and passes corresponding tests:")
_SPLIT = "-[[]]-this-is-really-our-highest-priority-[[]]-"


def evalplus_prompt(tokenizer, task_prompt: str) -> str:
    user = f"{INSTRUCTION_PREFIX}\n```\n{task_prompt.strip()}\n```\n"
    assistant = f"{RESPONSE_PREFIX}\n```python\n{_SPLIT}\n```\n"
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}], tokenize=False)
    return text.split(_SPLIT)[0]


def generate(out_path: str, adapter_path: str | None = None, max_tokens: int = 768) -> str:
    from evalplus.data import get_mbpp_plus
    from evalplus.sanitize import sanitize
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    import evaluate

    problems = get_mbpp_plus()
    tok = AutoTokenizer.from_pretrained(common.MODEL_NAME)
    ids = sorted(problems)
    prompts = [evalplus_prompt(tok, problems[i]["prompt"]) for i in ids]
    llm = evaluate.make_llm()
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    lora = LoRARequest("adapter", 1, adapter_path) if adapter_path else None
    outs = llm.generate(prompts, sp, lora_request=lora)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        for i, o in zip(ids, outs):
            raw = o.outputs[0].text
            code = raw.split("```")[0]  # prefill opened the block; stop at its close
            sol = sanitize(code, entrypoint=problems[i]["entry_point"])
            fh.write(json.dumps({"task_id": i, "solution": sol, "raw": raw}) + "\n")
    print(f"wrote {len(ids)} samples -> {out_path}")
    return out_path


def score(samples_path: str) -> dict:
    from evalplus.evaluate import evaluate as ep_evaluate

    ep_evaluate(dataset="mbpp", samples=samples_path, i_just_wanna_run=True)
    res_path = samples_path.replace(".jsonl", "_eval_results.json")
    res = json.load(open(res_path))["eval"]
    n = len(res)
    base = sum(r[0]["base_status"] == "pass" for r in res.values())
    plus = sum(r[0]["base_status"] == "pass" and r[0]["plus_status"] == "pass" for r in res.values())
    out = {"n": n, "mbpp_base_pass@1": base / n, "mbpp_plus_pass@1": plus / n,
           "per_task": {k: {"base": r[0]["base_status"] == "pass",
                            "plus": r[0]["base_status"] == "pass" and r[0]["plus_status"] == "pass"}
                        for k, r in res.items()}}
    with open(samples_path.replace(".jsonl", "_summary.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"MBPP base {out['mbpp_base_pass@1']:.3f} | MBPP+ {out['mbpp_plus_pass@1']:.3f} (n={n})")
    return out
