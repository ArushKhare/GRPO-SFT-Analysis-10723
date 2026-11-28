"""
evaluate.py -- one evaluation path for every method.

vLLM generates (base model, or base + a LoRA adapter, never merged), then
tools.score_many executes each completion against the task's tests. Prompts,
decoding and harness are identical across base / SFT / GRPO.

Per-completion records keep the prompt id, raw completion, extracted code,
per-test outcomes, status (failure category) and token count, so every number
in the report can be recomputed and audited.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from collections import Counter, defaultdict

import common
import tools


def make_llm(max_loras: int = 4, gpu_memory_utilization: float = 0.88, seed: int = 0):
    from vllm import LLM

    return LLM(model=common.MODEL_NAME, dtype="bfloat16", enable_lora=True,
               max_lora_rank=common.LORA["r"], max_loras=max_loras,
               max_model_len=common.MAX_MODEL_LEN, gpu_memory_utilization=gpu_memory_utilization,
               seed=seed, enable_prefix_caching=True)


def generate(llm, conversations, adapter_path=None, adapter_id=1, n=1, temperature=0.0,
             seed=0, max_tokens=common.MAX_COMPLETION_TOKENS, add_generation_prompt=True,
             continue_final_message=False):
    """Returns list (per prompt) of list (per sample) of (text, n_tokens)."""
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    sp = SamplingParams(n=n, temperature=temperature, top_p=1.0, max_tokens=max_tokens, seed=seed)
    lora = LoRARequest(f"adapter{adapter_id}", adapter_id, adapter_path) if adapter_path else None
    outs = llm.chat(conversations, sp, lora_request=lora, use_tqdm=True,
                    add_generation_prompt=add_generation_prompt,
                    continue_final_message=continue_final_message)
    return [[(c.text, len(c.token_ids)) for c in o.outputs] for o in outs]


def summarize(records: list[dict]) -> dict:
    """Pass@1 = mean over tasks of the fraction of samples that pass all tests
    (with greedy n=1 this is plain strict accuracy)."""
    by_task = defaultdict(list)
    for r in records:
        by_task[r["task_id"]].append(r)

    def agg(task_ids):
        if not task_ids:
            return None
        p1 = [statistics.mean(r["strict"] for r in by_task[t]) for t in task_ids]
        fr = [statistics.mean(r["pass_frac"] for r in by_task[t]) for t in task_ids]
        return {"n": len(task_ids), "pass@1": statistics.mean(p1), "mean_test_frac": statistics.mean(fr)}

    tids = list(by_task)
    meta = {t: by_task[t][0] for t in tids}
    out = {"overall": agg(tids), "by_format": {}, "by_difficulty": {}, "by_cell": {}}
    for key, field in [("by_format", "task_type"), ("by_difficulty", "difficulty")]:
        groups = defaultdict(list)
        for t in tids:
            groups[meta[t][field]].append(t)
        out[key] = {g: agg(v) for g, v in sorted(groups.items())}
    cells = defaultdict(list)
    for t in tids:
        cells[f"{meta[t]['task_type']}/{meta[t]['difficulty']}"].append(t)
    out["by_cell"] = {g: agg(v) for g, v in sorted(cells.items())}
    out["status_counts"] = dict(Counter(r["status"] for r in records))
    out["mean_completion_tokens"] = statistics.mean(r["completion_tokens"] for r in records)
    out["n_samples"] = len(records)
    return out


def eval_tasks(llm, tasks, adapter_path=None, adapter_id=1, n=1, temperature=0.0, seed=0,
               workers=None) -> list[dict]:
    convs = [common.messages(t) for t in tasks]
    gens = generate(llm, convs, adapter_path, adapter_id, n=n, temperature=temperature, seed=seed)
    items, meta = [], []
    for t, samples in zip(tasks, gens):
        tests = common.task_tests(t)
        for i, (text, ntok) in enumerate(samples):
            items.append((text, t["task_type"], t["func_name"], tests))
            meta.append((t, i, text, ntok))
    t0 = time.time()
    scored = tools.score_many(items, workers=workers)
    print(f"scored {len(items)} completions in {time.time() - t0:.0f}s", flush=True)
    records = []
    for (t, i, text, ntok), s in zip(meta, scored):
        records.append({
            "task_id": t["task_id"], "task_type": t["task_type"], "difficulty": t["difficulty"],
            "sample": i, "completion": text, "code": s["code"], "completion_tokens": ntok,
            "status": s["status"], "error": s["error"], "passed": s["passed"],
            "pass_frac": s["pass_frac"], "strict": s["strict"],
        })
    return records


def run(split_path, adapters: dict, out_dir, n=1, temperature=0.0, seed=0, limit=None):
    """adapters: {run_name: adapter_dir or None for the frozen base}."""
    os.makedirs(out_dir, exist_ok=True)
    tasks = common.load_jsonl(split_path)[:limit] if limit else common.load_jsonl(split_path)
    llm = make_llm(seed=seed)
    summaries = {}
    for k, (name, path) in enumerate(adapters.items(), start=1):
        t0 = time.time()
        recs = eval_tasks(llm, tasks, path, adapter_id=k, n=n, temperature=temperature, seed=seed)
        common.write_jsonl(f"{out_dir}/{name}.records.jsonl", recs)
        s = summarize(recs)
        s.update(adapter=path, split=split_path, n_per_task=n, temperature=temperature,
                 seed=seed, wall_s=time.time() - t0)
        with open(f"{out_dir}/{name}.summary.json", "w") as fh:
            json.dump(s, fh, indent=2)
        summaries[name] = s
        o = s["overall"]
        print(f"[{name}] pass@1={o['pass@1']:.3f} mean_test_frac={o['mean_test_frac']:.3f} "
              f"n={o['n']} statuses={s['status_counts']}", flush=True)
    return summaries


def probe(split_path, out_path, k=8, temperature=common.TRAIN_TEMPERATURE, seed=0):
    """Difficulty probe on TRAIN prompts: k base-model samples at the training
    temperature. A prompt is 'mixed' if its fractional rewards are not all
    equal (non-zero group variance) -- exactly the groups GRPO learns from."""
    tasks = common.load_jsonl(split_path)
    llm = make_llm(seed=seed)
    recs = eval_tasks(llm, tasks, n=k, temperature=temperature, seed=seed)
    by_task = defaultdict(list)
    for r in recs:
        by_task[r["task_id"]].append(r)
    rows = []
    for t in tasks:
        rs = by_task[t["task_id"]]
        fr = [r["pass_frac"] for r in rs]
        rows.append({"task_id": t["task_id"], "task_type": t["task_type"], "difficulty": t["difficulty"],
                     "mean_frac": statistics.mean(fr), "std_frac": statistics.pstdev(fr),
                     "n_strict": sum(r["strict"] for r in rs),
                     "mixed_fractional": len(set(fr)) > 1,
                     "mixed_binary": 0 < sum(r["strict"] for r in rs) < len(rs)})
    common.write_jsonl(out_path, rows)
    n = len(rows)
    stats = {"n": n,
             "zero_var_fractional": sum(not r["mixed_fractional"] for r in rows) / n,
             "zero_var_binary": sum(not r["mixed_binary"] for r in rows) / n,
             "mean_base_frac": statistics.mean(r["mean_frac"] for r in rows)}
    print(json.dumps(stats, indent=2))
    return stats
