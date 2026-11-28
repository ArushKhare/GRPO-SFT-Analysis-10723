"""
build_splits.py -- leakage-free APPS splits + audit manifest.

Pipeline (APPS *train* split only; MBPP+ is never sampled):
  1. normalize each row -> {task_id, task_type, instruction, func_name, tests,
     difficulty, source, starter_code}; record parse status for every row
  2. verify: some reference solution (first 5 that parse) must pass all kept tests
  3. hash-dedup normalized statements (also audited against MBPP+ prompts)
  4. stratify val / test by (format, difficulty) with a per-cell floor so the
     small competition tier survives, THEN sample <= 3000 train prompts from
     what remains
  5. write train/val/test JSONL, sft_train.jsonl (train prompts + verified
     reference), manifest.jsonl (every APPS row: hash, parse/verify status,
     split) and split_summary.json (counts + held-out hash digests)

Executes dataset reference solutions -> run inside a container (Modal).
Usage: python build_splits.py --out-dir /data/splits
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import common
import tools

warnings.filterwarnings("ignore", category=SyntaxWarning)

MAX_TESTS_EVAL = 20       # val/test: stricter
MAX_TESTS_TRAIN = 8       # train: keeps the reward cheap
MAX_STDIN_CHARS = 20_000
MAX_INSTRUCTION_CHARS = 8_000  # ~2k tokens; keeps prompt+completion < MAX_MODEL_LEN
MAX_REFS_TRIED = 5


def norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()


def _as_text(x) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        return "\n".join(_as_text(e) for e in x)
    return str(x)


def normalize_apps(row) -> tuple[dict | None, str]:
    """Returns (task, parse_status)."""
    pid = row["problem_id"]
    try:
        io = json.loads(row["input_output"]) if row.get("input_output") else {}
    except Exception:
        return None, "bad_io_json"
    inputs, outputs = io.get("inputs", []), io.get("outputs", [])
    if not inputs or len(inputs) != len(outputs):
        return None, "no_tests"
    try:
        sols = json.loads(row["solutions"]) if row.get("solutions") else []
    except Exception:
        return None, "bad_solutions_json"
    refs = []
    for s in sols:
        try:
            ast.parse(s)
            refs.append(s)
        except Exception:
            continue
        if len(refs) >= MAX_REFS_TRIED:
            break
    if not refs:
        return None, "no_py3_solution"
    question = row["question"].strip()
    if len(question) > MAX_INSTRUCTION_CHARS:
        return None, "too_long"
    starter = (row.get("starter_code") or "").strip()

    if "fn_name" in io:
        fn = io["fn_name"]
        tests = []
        for args, expected in zip(inputs, outputs):
            if not isinstance(args, list):
                return None, "bad_call_args"
            if isinstance(expected, list) and len(expected) == 1:
                expected = expected[0]  # APPS wraps call outputs in a singleton list
            tests.append({"args": args, "expected": expected})
        instruction = f"{question}\n\nImplement your solution as a Python function named `{fn}`."
        if starter:
            instruction += f" Use this starter code:\n```python\n{starter}\n```"
        task = {"task_type": "call", "func_name": fn, "tests": tests}
    else:
        tests = [{"stdin": _as_text(i), "expected_stdout": _as_text(o)} for i, o in zip(inputs, outputs)]
        tests = [t for t in tests if len(t["stdin"]) <= MAX_STDIN_CHARS]
        if not tests:
            return None, "stdin_too_large"
        instruction = question
        task = {"task_type": "stdio", "func_name": None, "tests": tests}
    task["tests"] = task["tests"][:MAX_TESTS_EVAL]
    task.update(task_id=f"apps-train-{pid}", instruction=instruction, difficulty=row["difficulty"],
                source="apps", url=row.get("url", ""), _refs=refs)
    return task, "ok"


def verify(task) -> tuple[str, str | None]:
    """Find a reference that passes every kept test. Returns (status, ref)."""
    last = "fail"
    for ref in task["_refs"]:
        r = tools.execute(ref, task["task_type"], task["func_name"], task["tests"])
        if r["strict"]:
            return "pass", ref
        last = f"fail:{r['status']}"
    return last, None


def stratified_take(pool, n, floor, rng):
    """Proportional allocation over (format, difficulty) cells with a per-cell
    floor (capped at a third of the cell). Removes picked tasks from `pool`."""
    cells = defaultdict(list)
    for t in pool:
        cells[(t["task_type"], t["difficulty"])].append(t)
    total = len(pool)
    picked = []
    for key in sorted(cells):
        c = cells[key]
        rng.shuffle(c)
        k = max(min(floor, len(c) // 3), round(n * len(c) / total))
        picked += c[:k]
    ids = {t["task_id"] for t in picked}
    pool[:] = [t for t in pool if t["task_id"] not in ids]
    return picked


def public_row(t, max_tests):
    return {"task_id": t["task_id"], "task_type": t["task_type"], "instruction": t["instruction"],
            "func_name": t["func_name"], "tests": json.dumps(t["tests"][:max_tests]),
            "difficulty": t["difficulty"], "source": t["source"], "hash": t["hash"]}


def mbpp_plus_hashes() -> set[str]:
    from datasets import load_dataset

    ds = load_dataset("evalplus/mbppplus", split="test")
    return {norm_hash(r["prompt"]) for r in ds}


def build(out_dir, n_val=200, n_test=500, n_train=3000, val_floor=10, test_floor=25,
          seed=42, limit=None, workers=32):
    from datasets import load_dataset

    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    # The parquet mirror stores train under all/ AND per-difficulty dirs; loading
    # without data_dir reads every problem twice. Read only all/train.
    ds = load_dataset("codeparrot/apps", revision="refs/convert/parquet", data_dir="all", split="train")
    if limit:
        ds = ds.select(range(limit))
    print(f"APPS train rows: {len(ds)}")

    manifest, tasks = {}, []
    for row in ds:
        task, status = normalize_apps(row)
        tid = f"apps-train-{row['problem_id']}"
        manifest[tid] = {"task_id": tid, "hash": norm_hash(row["question"]),
                         "difficulty": row["difficulty"], "format": None,
                         "parse_status": status, "verify_status": None, "split": "excluded"}
        if task:
            task["hash"] = manifest[tid]["hash"]
            manifest[tid]["format"] = task["task_type"]
            tasks.append(task)
    print(f"parsed ok: {len(tasks)}", Counter(m["parse_status"] for m in manifest.values()))

    with ThreadPoolExecutor(workers) as ex:
        outcomes = list(ex.map(verify, tasks))
    verified = []
    for t, (status, ref) in zip(tasks, outcomes):
        manifest[t["task_id"]]["verify_status"] = status
        if ref:
            t["reference"] = ref
            verified.append(t)
    print(f"verified: {len(verified)} / {len(tasks)}")

    # Hash dedup (keep first occurrence by problem id order).
    seen, deduped = set(), []
    for t in verified:
        if t["hash"] in seen:
            manifest[t["task_id"]]["split"] = "excluded_duplicate"
            continue
        seen.add(t["hash"])
        deduped.append(t)
    print(f"after dedup: {len(deduped)}")

    try:
        mbpp = mbpp_plus_hashes()
        overlap = [t for t in deduped if t["hash"] in mbpp]
        mbpp_audit = {"mbpp_plus_prompts_hashed": len(mbpp), "apps_overlap": len(overlap)}
        deduped = [t for t in deduped if t["hash"] not in mbpp]
    except Exception as e:  # audit is best-effort; record the failure
        mbpp_audit = {"error": str(e)[:200]}
    print("MBPP+ audit:", mbpp_audit)

    pool = sorted(deduped, key=lambda t: t["task_id"])
    rng.shuffle(pool)
    test = stratified_take(pool, n_test, test_floor, rng)
    val = stratified_take(pool, n_val, val_floor, rng)
    rng.shuffle(pool)
    train, unused = pool[:n_train], pool[n_train:]

    for name, rows in [("test", test), ("val", val), ("train", train), ("pool_unused", unused)]:
        for t in rows:
            manifest[t["task_id"]]["split"] = name

    common.write_jsonl(f"{out_dir}/test.jsonl", [public_row(t, MAX_TESTS_EVAL) for t in test])
    common.write_jsonl(f"{out_dir}/val.jsonl", [public_row(t, MAX_TESTS_EVAL) for t in val])
    common.write_jsonl(f"{out_dir}/train.jsonl", [public_row(t, MAX_TESTS_TRAIN) for t in train])
    common.write_jsonl(f"{out_dir}/sft_train.jsonl",
                       [{**public_row(t, MAX_TESTS_TRAIN), "reference": t["reference"]} for t in train])
    common.write_jsonl(f"{out_dir}/manifest.jsonl", sorted(manifest.values(), key=lambda m: m["task_id"]))

    def cells(rows):
        return {f"{a}/{b}": n for (a, b), n in sorted(Counter((t["task_type"], t["difficulty"]) for t in rows).items())}

    def digest(rows):
        return hashlib.sha256("\n".join(sorted(t["hash"] for t in rows)).encode()).hexdigest()

    summary = {
        "seed": seed, "apps_rows": len(ds),
        "parse_status": dict(Counter(m["parse_status"] for m in manifest.values())),
        "verified": len(verified), "after_dedup": len(deduped), "mbpp_plus_audit": mbpp_audit,
        "splits": {name: {"n": len(rows), "cells": cells(rows), "hash_digest": digest(rows)}
                   for name, rows in [("train", train), ("val", val), ("test", test)]},
        "unused_pool": len(unused),
        "disjoint": not ({t["hash"] for t in train} & {t["hash"] for t in val + test}
                         or {t["hash"] for t in val} & {t["hash"] for t in test}),
        "max_tests": {"train": MAX_TESTS_TRAIN, "val/test": MAX_TESTS_EVAL},
    }
    with open(f"{out_dir}/split_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="splits")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    build(a.out_dir, seed=a.seed, limit=a.limit)
