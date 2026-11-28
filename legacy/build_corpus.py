"""
build_corpus.py

Curate an advanced-coding training corpus for the GRPO pipeline from existing,
already-verified public datasets, and normalize everything into the single row
schema that main.build_dataset expects:

    {"task_type": "call"|"stdio",
     "instruction": str,
     "func_name":   str|null,          # for "call"; null for "stdio"
     "tests":       "<json string>",   # call:  [{"args":[...],"expected":...}]
                                        # stdio: [{"stdin":..,"expected_stdout":..}]
     "difficulty":  str,
     "source":      str}

Pipeline:  load sources -> normalize -> verify reference solution passes its own
tests -> dedup -> (optional) difficulty probe -> difficulty-balanced sample ->
write train + eval JSONL.

The verify step is the main quality gate: a problem is kept only if its dataset
reference solution actually passes the tests we extracted, which throws out rows
whose tests we parsed wrong or whose expected output is ambiguous.

Sources (check each dataset's LICENSE before redistributing anything you build):
  - codeparrot/apps      (APPS)         -- backbone; stdio + call, difficulty labels
  - evalplus/mbppplus    (MBPP+)        -- easy call-based tier
  - deepmind/code_contests (CodeContests) -- hard stdio tier (large; opt-in)

Usage:
    python build_corpus.py --sources apps,mbpp --limit 200        # quick check
    python build_corpus.py --sources apps,mbpp,code_contests \\
        --n-train 3000 --n-eval 300 --out-train train_tasks.jsonl --out-eval eval_tasks.jsonl
    # optional: concentrate on learnable problems (needs a GPU; run on Modal)
    python build_corpus.py --sources apps --probe --probe-model Qwen/Qwen2.5-Coder-0.5B-Instruct
"""

import argparse
import ast
import hashlib
import json
import random
import warnings

import tools

# APPS bundles Python-2 reference solutions (10L, 0777, `print x`, ...). We probe
# each with ast.parse to find a valid Python-3 one; the Py2 ones emit noisy
# SyntaxWarnings on their way to failing the parse, which we then skip -- so the
# warnings are just the filter working. Silence them to keep build output clean.
warnings.filterwarnings("ignore", category=SyntaxWarning)

# Cap tests per problem so the reward stays cheap (each test is a subprocess),
# and skip pathologically large stdin so a rollout can't stall on one problem.
MAX_TESTS_PER_TASK = 8
MAX_STDIN_CHARS = 4000


# --------------------------------------------------------------------------
# Normalizers: dataset row -> unified task dict (plus a private "reference"
# solution used only for verification, stripped before writing).
# Each is defensive: anything malformed returns None and is skipped, so a schema
# quirk in one row never aborts the whole build.
# --------------------------------------------------------------------------


def _as_text(x) -> str:
    """Coerce a stdin/stdout value to a string. APPS/CodeContests sometimes give
    a test's I/O as a list of lines rather than one string."""
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        return "\n".join(_as_text(e) for e in x)
    return str(x)


def _first_python_solution(solutions) -> str | None:
    """APPS `solutions` is a JSON list of source strings; return the first that
    parses as Python."""
    for sol in solutions:
        try:
            ast.parse(sol)
            return sol
        except SyntaxError:
            continue
    return None


def normalize_apps(row):
    try:
        io = json.loads(row["input_output"]) if row.get("input_output") else {}
        inputs, outputs = io.get("inputs", []), io.get("outputs", [])
        if not inputs or len(inputs) != len(outputs):
            return None
        solutions = json.loads(row["solutions"]) if row.get("solutions") else []
        reference = _first_python_solution(solutions)
        if not reference:
            return None

        difficulty = row.get("difficulty", "unknown")
        instruction = row["question"].strip()

        if "fn_name" in io:  # call-based
            fn = io["fn_name"]
            tests = []
            for args, expected in zip(inputs, outputs):
                # APPS wraps some call outputs in a singleton list; unwrap so our
                # strict `func(*args) == expected` check matches the return value.
                if isinstance(expected, list) and len(expected) == 1:
                    expected = expected[0]
                tests.append({"args": args, "expected": expected})
            task = {"task_type": "call", "func_name": fn, "tests": tests}
        else:  # stdio
            tests = []
            for si, so in zip(inputs, outputs):
                si, so = _as_text(si), _as_text(so)
                if len(si) <= MAX_STDIN_CHARS:
                    tests.append({"stdin": si, "expected_stdout": so})
            if not tests:
                return None
            task = {"task_type": "stdio", "func_name": None, "tests": tests}

        task.update(instruction=instruction, difficulty=difficulty, source="apps", reference=reference)
        return task
    except Exception:
        return None


def _asserts_to_tests(test_list):
    """Parse MBPP-style `assert func(args) == expected` strings into
    {args, expected} dicts. Returns (func_name, tests) or (None, []) if we can't
    parse them into literals (skip anything non-literal rather than guess)."""
    func_name, tests = None, []
    for line in test_list:
        try:
            node = ast.parse(line.strip(), mode="exec").body[0]
            cmp = node.test if isinstance(node, ast.Assert) else None
            if not isinstance(cmp, ast.Compare) or not isinstance(cmp.left, ast.Call):
                continue
            call, expected_node = cmp.left, cmp.comparators[0]
            fn = call.func.id if isinstance(call.func, ast.Name) else None
            args = [ast.literal_eval(a) for a in call.args]
            expected = ast.literal_eval(expected_node)
        except (ValueError, SyntaxError, AttributeError):
            continue
        if fn is None:
            continue
        func_name = func_name or fn
        if fn == func_name:
            tests.append({"args": args, "expected": expected})
    return func_name, tests


def normalize_mbpp(row):
    try:
        reference = row["code"]
        instruction = (row.get("prompt") or row.get("text") or "").strip()
        func_name, tests = _asserts_to_tests(row.get("test_list", []))
        if not func_name or not tests or not instruction:
            return None
        # MBPP gives only the terse description; name the function explicitly so
        # the model produces a matching signature.
        instruction = f"{instruction}\nWrite a function named `{func_name}`."
        return {
            "task_type": "call",
            "func_name": func_name,
            "tests": tests,
            "instruction": instruction,
            "difficulty": "introductory",
            "source": "mbpp+",
            "reference": reference,
        }
    except Exception:
        return None


def normalize_code_contests(row):
    try:
        pub = row.get("public_tests") or {}
        ins, outs = pub.get("input", []), pub.get("output", [])
        tests = []
        for si, so in zip(ins, outs):
            si, so = _as_text(si), _as_text(so)
            if len(si) <= MAX_STDIN_CHARS:
                tests.append({"stdin": si, "expected_stdout": so})
        if not tests:
            return None
        # solutions: parallel lists of language codes (3 == PYTHON3) and sources.
        sols = row.get("solutions") or {}
        langs, srcs = sols.get("language", []), sols.get("solution", [])
        reference = next((s for lang, s in zip(langs, srcs) if lang == 3), None)
        if not reference:
            return None
        diff_map = {1: "introductory", 2: "interview", 3: "competition"}
        return {
            "task_type": "stdio",
            "func_name": None,
            "tests": tests,
            "instruction": row["description"].strip(),
            "difficulty": diff_map.get(row.get("difficulty"), "competition"),
            "source": "code_contests",
            "reference": reference,
        }
    except Exception:
        return None


SOURCES = {
    # name -> (loader args, normalizer)
    # APPS ships a loading script (apps.py), which datasets>=4 no longer runs, so
    # load its auto-generated Parquet mirror on the refs/convert/parquet branch
    # (single "default" config) instead.
    "apps": (dict(path="codeparrot/apps", revision="refs/convert/parquet", split="train"), normalize_apps),
    "mbpp": (dict(path="evalplus/mbppplus", split="test"), normalize_mbpp),
    "code_contests": (dict(path="deepmind/code_contests", split="train"), normalize_code_contests),
}


# --------------------------------------------------------------------------
# Verify / dedup / balance
# --------------------------------------------------------------------------


def verify_task(task, timeout_s=5.0) -> bool:
    """Keep the task only if its reference solution passes the tests we built
    (capped to MAX_TESTS_PER_TASK). This is the core quality filter. Any task
    whose tests can't even be run/serialized (e.g. dict-with-tuple-key expected
    that JSON can't carry) is treated as unverifiable and dropped."""
    task["tests"] = task["tests"][:MAX_TESTS_PER_TASK]
    try:
        out = tools.run_task(task["reference"], task["task_type"], task["func_name"], task["tests"], timeout_s)
    except Exception:
        return False  # unrunnable/unserializable test -> drop, never abort the build
    results = out["results"]
    return not out["error"] and bool(results) and all(r["passed"] for r in results)


def _dedup_key(task) -> str:
    return hashlib.sha1(" ".join(task["instruction"].split()).encode()).hexdigest()


def dedup(tasks):
    seen, out = set(), []
    for t in tasks:
        k = _dedup_key(t)
        if k not in seen:
            seen.add(k)
            out.append(t)
    return out


def balance_sample(tasks, n, rng):
    """Sample ~n tasks with an even spread across difficulty tiers so the corpus
    isn't all-hard (keeps a fraction in the learnable band as the policy improves)."""
    if n is None or len(tasks) <= n:
        return tasks
    buckets = {}
    for t in tasks:
        buckets.setdefault(t["difficulty"], []).append(t)
    for b in buckets.values():
        rng.shuffle(b)
    per = max(1, n // len(buckets))
    picked, leftover = [], []
    for b in buckets.values():
        picked.extend(b[:per])
        leftover.extend(b[per:])
    rng.shuffle(leftover)
    picked.extend(leftover[: max(0, n - len(picked))])
    rng.shuffle(picked)
    return picked[:n]


# --------------------------------------------------------------------------
# Optional difficulty probe: keep problems the base model solves *sometimes*
# (0 < pass-rate < 1) -- the highest-leverage filter for GRPO, since same-reward
# groups yield no gradient. Needs a GPU; run it on Modal, not your laptop.
# --------------------------------------------------------------------------


def difficulty_probe(tasks, model_name, k=4, low=0.05, high=0.95, temperature=0.8, max_new_tokens=512, cap=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import main  # reuse the exact prompts + code extraction the trainer uses

    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    probe_set = tasks if cap is None else tasks[:cap]
    kept = []
    for i, task in enumerate(probe_set):
        system = main.SYSTEM_PROMPT_STDIO if task["task_type"] == "stdio" else main.SYSTEM_PROMPT_CALL
        messages = [{"role": "system", "content": system}, {"role": "user", "content": task["instruction"]}]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt").to(device)
        gen = model.generate(
            **inputs,
            do_sample=True,
            temperature=temperature,
            num_return_sequences=k,
            max_new_tokens=max_new_tokens,
            pad_token_id=tok.pad_token_id,
        )
        completions = tok.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        solved = 0
        for c in completions:
            code = main._extract_code(c)
            out = tools.run_task(code, task["task_type"], task["func_name"], task["tests"], 5.0)
            if not out["error"] and out["results"] and all(r["passed"] for r in out["results"]):
                solved += 1
        p = solved / k
        if low < p < high:
            kept.append(task)
        if (i + 1) % 25 == 0:
            print(f"  probed {i + 1}/{len(probe_set)} | kept {len(kept)}")
    print(f"difficulty probe: kept {len(kept)}/{len(probe_set)} in ({low}, {high})")
    return kept


# --------------------------------------------------------------------------


def write_jsonl(path, tasks):
    with open(path, "w") as fh:
        for t in tasks:
            row = {
                "task_type": t["task_type"],
                "instruction": t["instruction"],
                "func_name": t["func_name"],
                "tests": json.dumps(t["tests"]),  # JSON string -> Arrow-safe column
                "difficulty": t["difficulty"],
                "source": t["source"],
            }
            fh.write(json.dumps(row) + "\n")
    print(f"wrote {len(tasks)} tasks -> {path}")


def main_build():
    from datasets import load_dataset

    ap = argparse.ArgumentParser(description="Curate an advanced-coding GRPO corpus")
    ap.add_argument("--sources", default="apps,mbpp", help="comma list: apps,mbpp,code_contests")
    ap.add_argument("--limit", type=int, default=None, help="cap rows read per source (quick tests)")
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--out-train", default="train_tasks.jsonl")
    ap.add_argument("--out-eval", default="eval_tasks.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--probe", action="store_true", help="run the base-model difficulty probe (needs a GPU)")
    ap.add_argument("--probe-model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--probe-k", type=int, default=4)
    ap.add_argument("--probe-low", type=float, default=0.05)
    ap.add_argument("--probe-high", type=float, default=0.95)
    ap.add_argument("--probe-cap", type=int, default=None, help="max tasks to probe (probe is slow)")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    # 1. Load + normalize each source.
    normalized = []
    for name in [s.strip() for s in args.sources.split(",") if s.strip()]:
        if name not in SOURCES:
            print(f"skip unknown source: {name}")
            continue
        load_kwargs, normalizer = SOURCES[name]
        print(f"loading {name} ({load_kwargs['path']}) ...")
        ds = load_dataset(**load_kwargs)
        if args.limit:
            ds = ds.select(range(min(args.limit, len(ds))))
        n0 = len(normalized)
        for row in ds:
            t = normalizer(row)
            if t:
                normalized.append(t)
        print(f"  normalized {len(normalized) - n0} from {name}")

    # 2. Dedup, then verify reference solutions (quality gate).
    normalized = dedup(normalized)
    print(f"after dedup: {len(normalized)}")
    verified = [t for t in normalized if verify_task(t)]
    print(f"after verify: {len(verified)}  (dropped {len(normalized) - len(verified)} unverifiable)")

    # 3. Optional difficulty probe.
    if args.probe:
        rng.shuffle(verified)
        verified = difficulty_probe(
            verified, args.probe_model, k=args.probe_k,
            low=args.probe_low, high=args.probe_high, cap=args.probe_cap,
        )

    # 4. Split disjoint eval + train, difficulty-balanced. Drop the private
    #    reference field on the way out (only tests are needed for training).
    rng.shuffle(verified)
    # Cap eval at ~20% of the pool so a small build doesn't put everything in
    # eval and leave train empty.
    n_eval = min(args.n_eval, len(verified) // 5)
    eval_tasks = verified[:n_eval]
    train_pool = verified[n_eval:]
    train_tasks = balance_sample(train_pool, args.n_train, rng)

    write_jsonl(args.out_eval, eval_tasks)
    write_jsonl(args.out_train, train_tasks)

    # Difficulty breakdown so you can eyeball the spread.
    from collections import Counter
    print("train difficulty:", dict(Counter(t["difficulty"] for t in train_tasks)))
    print("train sources:", dict(Counter(t["source"] for t in train_tasks)))


if __name__ == "__main__":
    main_build()
