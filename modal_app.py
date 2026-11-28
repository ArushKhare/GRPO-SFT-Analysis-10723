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
                 "datasets>=3,<5", "accelerate>=1.4", "python-dotenv")
    # evalplus without its API-provider extras (openai/anthropic/gemini clients)
    .pip_install("evalplus==0.3.1", extra_options="--no-deps")
    .pip_install("wget", "tempdir", "multipledispatch", "appdirs", "termcolor", "fire",
                 "tree-sitter>=0.22", "tree-sitter-python>=0.21", "stop-sequencer", "rich", "psutil")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0", "TOKENIZERS_PARALLELISM": "false",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source(*SRC)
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
               "ok": exc[0] is None}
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


@app.function(**GPU, timeout=6 * HOUR)
def train_sft(name: str = "sft", epochs: int = 2, lr: float = 1e-4, seed: int = 42):
    import train_sft as T

    vol.reload()
    with _Compute(f"train-{name}", "H100"):
        T.train("/vol/splits/sft_train.jsonl", f"/vol/runs/{name}", epochs, lr, seed)
    vol.commit()


@app.function(**GPU, timeout=20 * HOUR)
def train_grpo(name: str = "grpo_frac", reward: str = "fractional", filtered: bool = False,
               max_prompts: int = 3000, prompts_per_step: int = 4, lr: float = 1e-5,
               seed: int = 42, resume: bool = False):
    import train_grpo as T

    vol.reload()
    probe_file = "/vol/probe/train_probe.jsonl" if filtered else None
    with _Compute(f"train-{name}", "H100"):
        T.train("/vol/splits/train.jsonl", f"/vol/runs/{name}", reward, probe_file, max_prompts,
                prompts_per_step, lr, seed=seed, resume=resume)
    vol.commit()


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
