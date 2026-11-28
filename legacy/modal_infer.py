"""
modal_infer.py

Run the trained GRPO agent for inference on Modal's GPU instead of locally.
A 7B model needs ~15GB resident just for bf16 weights -- more than a 24GB
Mac can spare alongside the OS and everything else, which causes swap
thrashing and makes local `generate()` calls crawl. This runs on the same
account/volumes as modal_train.py: the LoRA adapter comes straight from the
"grpo-checkpoints" Volume (no need to have pulled it locally), and the base
model reuses the "hf-cache" Volume already warmed by training.

One-time setup: same as modal_train.py (modal setup, huggingface secret).

Run it:
    modal run modal_infer.py --instruction "Write a function \`add(a, b)\` that returns a + b."
    modal run modal_infer.py --instruction "..." --task-type stdio
    modal run --detach modal_infer.py --eval-data eval_tasks.jsonl              # full corpus, ~300 tasks
    modal run modal_infer.py --eval-data eval_tasks.jsonl --limit 20            # quick partial run (fine without --detach)
    modal run modal_infer.py --instruction "..." --adapter-dir grpo_qwen2p5_coder_7b/checkpoint-2950
    modal run --detach modal_infer.py --eval-data eval_tasks.jsonl --adapter-dir base --output eval_baseline.json
        # ^ "base" skips the LoRA and evals the untrained model -- diff against
        #   a GRPO-adapter run's report to see the improvement from training.

A full-corpus eval takes 45-75 min of sequential HF generate, so --eval-data
SPAWNS the job (like modal_train.py's train) and returns immediately -- use
--detach so it survives your local client disconnecting/timing out. The report
(overall pass-rate, breakdown by task_type/difficulty, every row's instruction
+ pass-rate) is written straight to the "grpo-checkpoints" Volume as it's the
job that outlives the client, not the local CLI call. Pull it down with:
    modal volume get grpo-checkpoints eval_reports/<output-name> .
Watch progress with: modal app logs self-learner-grpo-infer
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements.txt")
    .pip_install("peft")
    .add_local_python_source("llm", "tools", "main")
)
EVAL_FILE = "eval_tasks.jsonl"
if os.path.exists(EVAL_FILE):
    image = image.add_local_file(EVAL_FILE, f"/root/{EVAL_FILE}")

app = modal.App("self-learner-grpo-infer")

# Same volumes modal_train.py wrote to: the adapter lives on "grpo-checkpoints",
# the base model download is cached on "hf-cache" from training.
checkpoints = modal.Volume.from_name("grpo-checkpoints", create_if_missing=False)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=False)

DEFAULT_ADAPTER = "/checkpoints/grpo_qwen2p5_coder_7b"
# Pass this as --adapter-dir to skip the LoRA entirely and eval the untrained
# base model -- the "old LLM" baseline to diff GRPO's improvement against.
BASE_MODEL_SENTINEL = "base"


def _load(adapter_dir: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import llm

    is_base = not adapter_dir or adapter_dir == BASE_MODEL_SENTINEL
    tokenizer_source = llm.MODEL_NAME if is_base else adapter_dir

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    model = AutoModelForCausalLM.from_pretrained(
        llm.MODEL_NAME, dtype=torch.bfloat16, low_cpu_mem_usage=True
    )
    if not is_base:
        model = PeftModel.from_pretrained(model, adapter_dir)
    model = model.cuda().eval()
    return tokenizer, model


def _generate(tokenizer, model, system: str, instruction: str, max_new_tokens: int) -> str:
    import torch

    messages = [{"role": "system", "content": system}, {"role": "user", "content": instruction}]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to("cuda")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.8,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


# L4 (24GB) is plenty for inference-only 7B bf16 (~15GB weights, no optimizer
# state/gradients) -- no need for the H100 training used.
@app.function(
    image=image,
    gpu="L4",
    timeout=30 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/checkpoints": checkpoints, "/root/.cache/huggingface": hf_cache},
)
def generate(instruction: str, task_type: str = "call", adapter_dir: str = DEFAULT_ADAPTER,
             max_new_tokens: int = 512) -> str:
    import main

    tokenizer, model = _load(adapter_dir)
    system = main.SYSTEM_PROMPT_STDIO if task_type == "stdio" else main.SYSTEM_PROMPT_CALL
    return _generate(tokenizer, model, system, instruction, max_new_tokens)


# Sequential HF generate over the whole corpus (no vLLM/batching here, unlike
# training) -- budget roughly 10-20s/task on an L4, so a few hundred tasks can
# run past an hour. Timeout generous accordingly; use --limit for a quick check.
@app.function(
    image=image,
    gpu="L4",
    timeout=3 * 60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/checkpoints": checkpoints, "/root/.cache/huggingface": hf_cache},
)
def eval_batch(data_path: str, adapter_dir: str = DEFAULT_ADAPTER, limit: int = None,
               report_name: str = "eval_report.json") -> dict:
    import json
    import os

    import main
    import tools

    tokenizer, model = _load(adapter_dir)
    rows = [json.loads(line) for line in open(data_path)]
    if limit:
        rows = rows[:limit]

    results = []
    for i, row in enumerate(rows, 1):
        system = main.SYSTEM_PROMPT_STDIO if row["task_type"] == "stdio" else main.SYSTEM_PROMPT_CALL
        text = _generate(tokenizer, model, system, row["instruction"], max_new_tokens=512)
        code = main._extract_code(text)
        tests = json.loads(row["tests"])
        try:
            out = tools.run_task(code, row["task_type"], row["func_name"] or None, tests, timeout_s=5.0)
            rate = sum(r["passed"] for r in out["results"]) / len(out["results"]) if out["results"] else 0.0
        except Exception:
            rate = 0.0
        results.append({
            "instruction": row["instruction"],
            "task_type": row["task_type"],
            "difficulty": row.get("difficulty"),
            "source": row.get("source"),
            "pass_rate": rate,
        })
        print(f"[{i}/{len(rows)}] pass-rate {rate:.0%}  {row['instruction'][:70]}", flush=True)

    def _breakdown(key):
        buckets = {}
        for r in results:
            buckets.setdefault(r[key], []).append(r["pass_rate"])
        return {k: {"n": len(v), "pass_rate": sum(v) / len(v)} for k, v in buckets.items()}

    overall = sum(r["pass_rate"] for r in results) / len(results) if results else 0.0
    report = {
        "adapter_dir": adapter_dir,
        "data_path": data_path,
        "overall_pass_rate": overall,
        "n": len(results),
        "by_task_type": _breakdown("task_type"),
        "by_difficulty": _breakdown("difficulty"),
        "results": results,
    }

    # Written to the Volume (not just returned) so the report survives even if
    # the local `modal run` client disconnects before this finishes -- the whole
    # reason --eval-data is spawned rather than awaited.
    report_dir = "/checkpoints/eval_reports"
    os.makedirs(report_dir, exist_ok=True)
    with open(os.path.join(report_dir, report_name), "w") as fh:
        json.dump(report, fh, indent=2)
    checkpoints.commit()

    print(f"\nOverall pass-rate: {overall:.1%} over {len(results)} tasks")
    print(f"Report saved to volume grpo-checkpoints:eval_reports/{report_name}")
    return report


@app.local_entrypoint()
def cli(instruction: str = None, task_type: str = "call", adapter_dir: str = DEFAULT_ADAPTER,
        max_new_tokens: int = 512, eval_data: str = None, limit: int = None, output: str = None):
    if eval_data:
        import os

        data_path = f"/root/{eval_data}" if eval_data == EVAL_FILE else eval_data
        report_name = output or f"eval_results_{os.path.basename(adapter_dir.rstrip('/'))}.json"

        if limit:
            # Small/quick: block and print inline, no need to spawn+detach.
            result = eval_batch.remote(data_path, adapter_dir=adapter_dir, limit=limit,
                                        report_name=report_name)
            print(f"\nOverall: {result['overall_pass_rate']:.1%} over {result['n']} tasks")
            return

        # Full corpus: spawn (not remote) so a disconnected/timed-out local
        # client doesn't cancel the job -- run with `modal run --detach`.
        call = eval_batch.spawn(data_path, adapter_dir=adapter_dir, limit=limit,
                                 report_name=report_name)
        print(f"Submitted eval job (call id: {call.object_id}).")
        print("Running on Modal -- safe to close your laptop if you used --detach.")
        print("Monitor: modal app logs self-learner-grpo-infer")
        print(f"When done, pull the report with:\n"
              f"  modal volume get grpo-checkpoints eval_reports/{report_name} .")
        return

    if not instruction:
        raise SystemExit("pass --instruction \"...\" or --eval-data <file.jsonl>")

    text = generate.remote(instruction, task_type=task_type, adapter_dir=adapter_dir,
                            max_new_tokens=max_new_tokens)
    print(text)
