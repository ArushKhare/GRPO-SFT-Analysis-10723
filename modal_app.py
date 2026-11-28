"""
modal_app.py -- every GPU/CPU stage of the project, on Modal.

All artifacts live on the Modal Volume "grpo-course" (mounted at /vol):
  /vol/splits/    train/val/test/sft_train JSONL, manifest, split_summary.json
  /vol/probe/     base-model difficulty probe on train prompts
  /vol/runs/<r>/  SFT / GRPO adapters + checkpoints + log_history.json
  /vol/eval/<r>/  per-completion records + summaries (val selection, test)
  /vol/mbpp/      MBPP+ samples and EvalPlus results
  /vol/compute/   one JSON per job: GPU type, wall seconds (-> GPU-hours table)

Stages (run from the repo root; add --detach for long jobs):
  modal run modal_app.py::build_data
  modal run modal_app.py::mbpp --run base
  modal run modal_app.py::eval_base
  modal run modal_app.py::probe
  modal run --detach modal_app.py::train_sft
  modal run --detach modal_app.py::train_grpo --name grpo_frac [--reward binary] [--filtered] [--max-prompts N]
  modal run --detach modal_app.py::select_and_test --run sft
  modal run --detach modal_app.py::select_and_test --run grpo_frac
  modal volume get grpo-course eval results/   (then: python analysis/report.py)
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import modal

SRC = ["common", "tools", "build_splits", "evaluate", "train_grpo", "train_sft", "mbpp_eval"]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.23.0", "trl==1.7.1", "transformers==4.57.6", "peft==0.17.1",
                 "datasets>=3,<5", "accelerate>=1.4", "python-dotenv", "matplotlib")
    # evalplus without its API-provider extras (openai/anthropic/gemini clients)
    .pip_install("evalplus==0.3.1", extra_options="--no-deps")
    .pip_install("wget", "tempdir", "multipledispatch", "appdirs", "termcolor", "fire",
                 "tree-sitter>=0.22", "tree-sitter-python>=0.21", "stop-sequencer", "rich", "psutil")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0", "TOKENIZERS_PARALLELISM": "false",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
          # FlashInfer's sampler JIT-compiles CUDA and needs nvcc (absent in slim image)
          "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_python_source(*SRC)
    .add_local_file("analysis/report.py", "/root/report.py")
)

app = modal.App("grpo-course-project")
vol = modal.Volume.from_name("grpo-course", create_if_missing=True)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
VOLS = {"/vol": vol, "/root/.cache/huggingface": hf_cache}
SECRETS = [modal.Secret.from_name("huggingface-secret")]
GPU = dict(image=image, gpu="H100", cpu=16.0, memory=65536, volumes=VOLS, secrets=SECRETS)
HOUR = 60 * 60


class _Compute:
    """Context manager that records wall time per job to /vol/compute/."""

    def __init__(self, job: str, gpu: str | None):
        self.job, self.gpu = job, gpu

    def __enter__(self):
        import time

        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        import json
        import time

        os.makedirs("/vol/compute", exist_ok=True)
        rec = {"job": self.job, "gpu": self.gpu, "start": self.t0, "wall_s": time.time() - self.t0,
               "ok": exc[0] is None, "call_id": modal.current_function_call_id()}
        with open(f"/vol/compute/{self.job}-{int(self.t0)}.json", "w") as fh:
            json.dump(rec, fh)
        vol.commit()


# ---------------------------------------------------------------- data


@app.function(image=image, cpu=32.0, memory=32768, volumes=VOLS, secrets=SECRETS, timeout=2 * HOUR)
def build_data(limit: int = 0, seed: int = 42):
    import build_splits

    with _Compute("build_data", None):
        out = "/vol/splits" if not limit else "/vol/splits_smoke"
        return build_splits.build(out, seed=seed, limit=limit or None)


# ---------------------------------------------------------------- evaluation


@app.function(**GPU, timeout=2 * HOUR)
def eval_adapters(split: str, adapters: dict, out_name: str, n: int = 1, temperature: float = 0.0,
                  limit: int = 0):
    import evaluate

    vol.reload()
    with _Compute(f"eval-{out_name}-{split}", "H100"):
        return evaluate.run(f"/vol/splits/{split}.jsonl", adapters, f"/vol/eval/{out_name}/{split}",
                            n=n, temperature=temperature, limit=limit or None)


@app.function(**GPU, timeout=2 * HOUR)
def eval_base(limit: int = 0):
    """Frozen base model, greedy, on val (reference only) and test."""
    import evaluate

    vol.reload()
    with _Compute("eval-base", "H100"):
        out = {}
        for split in ["val", "test"]:
            out[split] = evaluate.run(f"/vol/splits/{split}.jsonl", {"base": None},
                                      f"/vol/eval/base/{split}", limit=limit or None)
        return {s: v["base"]["overall"] for s, v in out.items()}


@app.function(**GPU, timeout=3 * HOUR)
def select_and_test(run: str, limit: int = 0):
    """Greedy-evaluate every checkpoint of a run on VAL, pick the best by mean
    test fraction (the validation reward), then evaluate only that one on TEST."""
    import glob
    import json

    import evaluate

    vol.reload()
    root = f"/vol/runs/{run}"
    ckpts = sorted(glob.glob(f"{root}/checkpoint-*"), key=lambda p: int(p.rsplit("-", 1)[1]))
    adapters = {os.path.basename(c): c for c in ckpts}
    if os.path.exists(f"{root}/adapter_model.safetensors"):
        adapters["final"] = root
    assert adapters, f"no adapters under {root}"
    with _Compute(f"select-{run}", "H100"):
        val = evaluate.run("/vol/splits/val.jsonl", adapters, f"/vol/eval/{run}/val", limit=limit or None)
        best = max(val, key=lambda k: (val[k]["overall"]["mean_test_frac"], val[k]["overall"]["pass@1"]))
        test = evaluate.run("/vol/splits/test.jsonl", {"selected": adapters[best]},
                            f"/vol/eval/{run}/test", limit=limit or None)
        sel = {"run": run, "selected": best, "adapter": adapters[best],
               "val": {k: v["overall"] for k, v in val.items()},
               "test": test["selected"]["overall"]}
        with open(f"/vol/eval/{run}/selection.json", "w") as fh:
            json.dump(sel, fh, indent=2)
    print(json.dumps(sel, indent=2))
    return sel


@app.function(**GPU, timeout=2 * HOUR)
def probe(k: int = 8, limit: int = 0):
    import common
    import evaluate

    vol.reload()
    path = "/vol/splits/train.jsonl"
    if limit:
        common.write_jsonl("/tmp/train_lim.jsonl", common.load_jsonl(path)[:limit])
        path = "/tmp/train_lim.jsonl"
    os.makedirs("/vol/probe", exist_ok=True)
    with _Compute("probe", "H100"):
        stats = evaluate.probe(path, "/vol/probe/train_probe.jsonl", k=k)
    with open("/vol/probe/probe_stats.json", "w") as fh:
        import json

        json.dump(stats, fh, indent=2)
    return stats


@app.function(**GPU, timeout=2 * HOUR)
def mbpp(run: str = "base"):
    """MBPP+ (EvalPlus) for the base model or a run's selected adapter."""
    import json

    import mbpp_eval

    vol.reload()
    adapter = None
    if run != "base":
        adapter = json.load(open(f"/vol/eval/{run}/selection.json"))["adapter"]
    os.makedirs("/vol/mbpp", exist_ok=True)
    with _Compute(f"mbpp-{run}", "H100"):
        path = mbpp_eval.generate(f"/vol/mbpp/{run}.jsonl", adapter)
        return {k: v for k, v in mbpp_eval.score(path).items() if k != "per_task"}


# ---------------------------------------------------------------- training


@app.function(**GPU, timeout=6 * HOUR, retries=modal.Retries(max_retries=1, initial_delay=30.0))
def train_sft(name: str = "sft", epochs: int = 2, lr: float = 1e-4, seed: int = 42):
    import glob

    import train_sft as T

    vol.reload()
    resume = bool(glob.glob(f"/vol/runs/{name}/checkpoint-*"))  # survive preemption
    with _Compute(f"train-{name}", "H100"):
        T.train("/vol/splits/sft_train.jsonl", f"/vol/runs/{name}", epochs, lr, seed, resume=resume)
    vol.commit()
    return name


@app.function(**GPU, timeout=20 * HOUR, retries=modal.Retries(max_retries=1, initial_delay=30.0))
def train_grpo(name: str = "grpo_frac", reward: str = "fractional", filtered: bool = False,
               max_prompts: int = 3000, prompts_per_step: int = 4, lr: float = 1e-5,
               seed: int = 42, resume: bool = False):
    import train_grpo as T

    vol.reload()
    import glob

    probe_file = "/vol/probe/train_probe.jsonl" if filtered else None
    resume = resume or bool(glob.glob(f"/vol/runs/{name}/checkpoint-*"))  # survive preemption
    with _Compute(f"train-{name}", "H100"):
        T.train("/vol/splits/train.jsonl", f"/vol/runs/{name}", reward, probe_file, max_prompts,
                prompts_per_step, lr, seed=seed, resume=resume)
    vol.commit()
    return name


@app.function(**GPU, timeout=1 * HOUR)
def smoke_gpu():
    """~10 min GPU wiring check: a 16-prompt GRPO run (4 steps). Follow with
    `modal run modal_app.py::select_and_test --run _smoke --limit 20`."""
    import train_grpo as T

    vol.reload()
    with _Compute("smoke", "H100"):
        T.train("/vol/splits/train.jsonl", "/vol/runs/_smoke", "fractional", None, max_prompts=16,
                prompts_per_step=4)
    vol.commit()
    return "ok"


# ---------------------------------------------------------------- orchestrator


def _status(stage, **info):
    import json
    import time

    os.makedirs("/vol/pipeline", exist_ok=True)
    path = "/vol/pipeline/status.jsonl"
    with open(path, "a") as fh:
        fh.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": stage, **info},
                            default=str) + "\n")
    vol.commit()
    print(f"[pipeline] {stage} {info}", flush=True)


def _try(stage, fn, *a, **kw):
    try:
        out = fn(*a, **kw)
        _status(stage, ok=True, result=out)
        return out
    except Exception as e:
        _status(stage, ok=False, error=repr(e)[:500])
        return None


@app.function(image=image, cpu=2.0, volumes=VOLS, timeout=24 * HOUR, nonpreemptible=True)
def pipeline(train_budget_h: float = 13.0, skip_data: bool = False):
    """Runs every stage on Modal; safe to close the laptop (launch with --detach).
    Progress: /vol/pipeline/status.jsonl. Report: /vol/report/REPORT.md.

    Budget guard: the GRPO smoke run's measured step time sets how many prompts
    each GRPO condition gets so the three runs fit in `train_budget_h` H100-hours.
    The main fractional run gets priority for the full 3000 prompts."""
    import json

    _status("start", train_budget_h=train_budget_h)
    if not skip_data:
        if _try("build_data", build_data.remote) is None:
            return
    vol.reload()
    if _try("smoke_train", smoke_gpu.remote) is None:
        return
    if _try("smoke_eval", select_and_test.remote, "_smoke", 20) is None:
        return

    vol.reload()
    logs = json.load(open("/vol/runs/_smoke/log_history.json"))
    st = [e["step_time"] for e in logs if "step_time" in e]
    sec_per_prompt = (sorted(st)[len(st) // 2] if st else 60.0) / 4  # 4 prompts/step
    n_train = sum(1 for _ in open("/vol/splits/train.jsonl"))
    full_h = n_train * sec_per_prompt / 3600
    main_prompts = n_train if full_h <= train_budget_h * 0.45 else int(train_budget_h * 0.45 * 3600 / sec_per_prompt)
    rest_h = max(0.0, train_budget_h - main_prompts * sec_per_prompt / 3600)
    abl_prompts = min(main_prompts, int(rest_h / 2 * 3600 / sec_per_prompt))
    plan = {"sec_per_prompt": sec_per_prompt, "n_train": n_train, "main_prompts": main_prompts,
            "ablation_prompts": abl_prompts, "est_train_h": (main_prompts + 2 * abl_prompts) * sec_per_prompt / 3600}
    _status("budget_plan", **plan)

    # Independent stages in parallel (separate H100s; same total GPU-hours).
    h_base, h_mbpp, h_probe = eval_base.spawn(), mbpp.spawn("base"), probe.spawn()
    h_sft = train_sft.spawn()
    h_frac = train_grpo.spawn(name="grpo_frac", max_prompts=main_prompts)
    h_bin = train_grpo.spawn(name="grpo_binary", reward="binary", max_prompts=abl_prompts)
    _try("probe", h_probe.get)
    h_filt = train_grpo.spawn(name="grpo_frac_filter", filtered=True, max_prompts=abl_prompts)
    _try("eval_base", h_base.get)
    _try("mbpp_base", h_mbpp.get)

    sel = {}
    for name, h in [("sft", h_sft), ("grpo_frac", h_frac), ("grpo_binary", h_bin), ("grpo_frac_filter", h_filt)]:
        if _try(f"train_{name}", h.get) is not None or os.path.exists(f"/vol/runs/{name}/run_info.json"):
            sel[name] = select_and_test.spawn(name)
    for name, h in sel.items():
        _try(f"select_{name}", h.get)
    for name in ["sft", "grpo_frac"]:
        if name in sel:
            _try(f"mbpp_{name}", mbpp.remote, name)

    vol.reload()
    import report

    _try("report", report.main, "/vol", "/vol/report")
    vol.commit()
    _status("done")


# ---------------------------------------------------------------- idempotent stages
# A restarted orchestrator must never delete results or launch a duplicate job
# writing into the same directory. Each stage leaves a marker on the volume:
#   /vol/jobs/<key>.json = {"call_id": ...}  -> reattach to the running call
#   the stage's own output file              -> stage is done, skip it


def _once(key: str, done_path: str, fn, *a, **kw):
    """Run fn.spawn(*a, **kw) at most once per key; reattach if already launched."""
    import json

    vol.reload()
    if os.path.exists(done_path):
        _status(key, ok=True, skipped="already done")
        return True
    marker = f"/vol/jobs/{key}.json"
    call = None
    if os.path.exists(marker):
        try:
            call = modal.FunctionCall.from_id(json.load(open(marker))["call_id"])
            _status(key, reattached=True)
        except Exception:
            call = None
    if call is None:
        call = fn.spawn(*a, **kw)
        os.makedirs("/vol/jobs", exist_ok=True)
        with open(marker, "w") as fh:
            json.dump({"call_id": call.object_id}, fh)
        vol.commit()
        _status(key, launched=call.object_id)
    return call


def _wait(key, call, done_path):
    if call is True:
        return True
    try:
        out = call.get()
        _status(key, ok=True, result=out)
    except Exception as e:
        _status(key, ok=False, error=repr(e)[:500])
    vol.reload()
    return os.path.exists(done_path)


@app.function(image=image, cpu=32.0, memory=32768, volumes=VOLS, secrets=SECRETS, timeout=2 * HOUR)
def audit_splits():
    """Rebuild splits with the fixed APPS loader (all/train only) into
    /vol/splits_v2 and check they are identical to the frozen /vol/splits that
    the seed-42 runs used. Identical -> install the corrected manifest and
    summary (the original double-counted 'verified'); split files untouched."""
    import json
    import shutil

    import build_splits
    import common

    with _Compute("audit_splits", None):
        build_splits.build("/vol/splits_v2", seed=42)
    report = {}
    for name in ["train", "val", "test", "sft_train"]:
        a = [(r["task_id"], r["hash"], r["tests"]) for r in common.load_jsonl(f"/vol/splits/{name}.jsonl")]
        b = [(r["task_id"], r["hash"], r["tests"]) for r in common.load_jsonl(f"/vol/splits_v2/{name}.jsonl")]
        report[name] = {"n_frozen": len(a), "n_rebuilt": len(b), "identical": a == b,
                        "same_task_set": {x[0] for x in a} == {x[0] for x in b}}
    report["all_identical"] = all(v["identical"] for v in report.values())
    # Contamination checks on the FROZEN splits (these gate the seed runs).
    fr = {n: common.load_jsonl(f"/vol/splits/{n}.jsonl") for n in ["train", "val", "test"]}
    hashes = {n: [r["hash"] for r in rows] for n, rows in fr.items()}
    report["no_dup_within_split"] = all(len(h) == len(set(h)) for h in hashes.values())
    report["disjoint_hashes"] = not (set(hashes["train"]) & set(hashes["val"]) or
                                     set(hashes["train"]) & set(hashes["test"]) or
                                     set(hashes["val"]) & set(hashes["test"]))
    report["all_from_apps_train"] = all(r["task_id"].startswith("apps-train-") for rows in fr.values() for r in rows)
    report["clean"] = report["no_dup_within_split"] and report["disjoint_hashes"] and report["all_from_apps_train"]
    if report["all_identical"]:
        shutil.copy("/vol/splits/split_summary.json", "/vol/splits/split_summary.v1_double_counted.json")
        shutil.copy("/vol/splits_v2/split_summary.json", "/vol/splits/split_summary.json")
        shutil.copy("/vol/splits_v2/manifest.jsonl", "/vol/splits/manifest.jsonl")
    with open("/vol/splits/audit.json", "w") as fh:
        json.dump(report, fh, indent=2)
    vol.commit()
    return report


@app.function(image=image, cpu=2.0, volumes=VOLS, timeout=24 * HOUR, nonpreemptible=True)
def seeds_pipeline(seeds: str = "43,44"):
    """Extra training seeds for the main comparison (SFT-LoRA and GRPO-LoRA,
    fractional reward). Same splits, prompts, LoRA, hyperparameters, selection
    rule and evaluator as seed 42; only the seed changes. Idempotent: safe to
    relaunch, never deletes anything."""
    seeds = [int(x) for x in seeds.split(",")]
    _status("seeds_start", seeds=seeds)

    audit = _try("audit_splits", audit_splits.remote)
    if not audit or not audit.get("clean"):
        _status("seeds_abort", reason="frozen splits failed contamination audit", audit=audit)
        return

    runs = []
    for sd in seeds:
        runs += [(f"sft_seed{sd}", train_sft, dict(name=f"sft_seed{sd}", seed=sd)),
                 (f"grpo_frac_seed{sd}", train_grpo, dict(name=f"grpo_frac_seed{sd}", seed=sd))]
    calls = {n: _once(f"train_{n}", f"/vol/runs/{n}/run_info.json", fn, **kw) for n, fn, kw in runs}
    sel_calls = {}
    for n, _, _ in runs:
        if _wait(f"train_{n}", calls[n], f"/vol/runs/{n}/run_info.json"):
            sel_calls[n] = _once(f"select_{n}", f"/vol/eval/{n}/selection.json", select_and_test, n)
    for n, c in sel_calls.items():
        if _wait(f"select_{n}", c, f"/vol/eval/{n}/selection.json"):
            c2 = _once(f"mbpp_{n}", f"/vol/mbpp/{n}_summary.json", mbpp, n)
            _wait(f"mbpp_{n}", c2, f"/vol/mbpp/{n}_summary.json")

    vol.reload()
    import report

    _try("report", report.main, "/vol", "/vol/report")
    vol.commit()
    _status("done")
