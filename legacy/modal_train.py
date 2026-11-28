"""
modal_train.py

Run the GRPO training on a Modal GPU (vLLM works here; it does not on Mac/MPS).

One-time setup:
    pip install modal
    modal setup                                   # auth this machine
    # Create a Modal secret holding your HF token (name must be "huggingface"):
    modal secret create huggingface HF_TOKEN=hf_xxx

Run it (use --detach so it keeps running after your laptop disconnects):
    modal run --detach modal_train.py                   # full run
    modal run --detach modal_train.py --smoke           # tiny wiring check on GPU
    modal run --detach modal_train.py --resume          # continue latest checkpoint

The entrypoint SPAWNS the job and returns in seconds, so your shell prompt comes
straight back and you can close your laptop -- training runs on Modal. Combined
with --detach the job survives the client exiting. Watch it at
https://modal.com/apps or `modal app logs <app-id>`.

Checkpoints are written every 50 steps to a persistent Modal Volume
("grpo-checkpoints") so they survive interruptions; --resume picks up the latest.
Pull the final adapter back with:
    modal volume get grpo-checkpoints /grpo_math_agent ./grpo_math_agent
"""

import os

# The local `modal run` client imports this project's source (which pulls in
# torch) to package it; on macOS that trips an OpenMP double-load abort. Harmless
# workaround, set before torch can load. No effect inside the Linux container.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import modal

# Corpus files built by build_corpus.py. Shipped into the image only if they
# exist on the host, so `modal run` still works before you've curated a corpus
# (it falls back to main.py's built-in placeholder tasks).
DATA_FILE = "train_tasks.jsonl"
EVAL_FILE = "eval_tasks.jsonl"

# --------------------------------------------------------------------------
# Image: install the project deps + vLLM, then bake in the source files. vLLM
# is added here (not in requirements.txt) so local Mac installs stay light.
# --------------------------------------------------------------------------
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements.txt")
    .pip_install("vllm<0.24")  # stay within the range this TRL release supports (0.14-0.23)
    .add_local_python_source("llm", "tools", "main")
)
if os.path.exists(DATA_FILE):
    image = image.add_local_file(DATA_FILE, f"/root/{DATA_FILE}")
if os.path.exists(EVAL_FILE):
    image = image.add_local_file(EVAL_FILE, f"/root/{EVAL_FILE}")

app = modal.App("self-learner-grpo")

# Persistent storage for checkpoints so they outlive the container.
checkpoints = modal.Volume.from_name("grpo-checkpoints", create_if_missing=True)

# Cache HF model downloads across runs so you don't re-download every time.
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)

# Per-model dir so 7B checkpoints don't collide with the old 0.5B ones (and
# --resume can't load a mismatched checkpoint). Bump this if you change models.
OUTPUT_DIR = "/checkpoints/grpo_qwen2p5_coder_7b"


@app.function(
    image=image,
    gpu="H100",                   # 80GB, very fast; ample headroom for a 0.5B + LoRA + vLLM (no OOM, no need for grad checkpointing)
    timeout=10 * 60 * 60,         # 10h; headroom for a full epoch + eval (Modal max is 24h)
    secrets=[modal.Secret.from_name("huggingface")],  # exposes HF_TOKEN as an env var
    volumes={"/checkpoints": checkpoints, "/root/.cache/huggingface": hf_cache},
)
def train(smoke: bool = False, data_path: str = None, eval_path: str = None,
          max_steps: int = 0, resume: bool = False):
    # Reduce CUDA allocator fragmentation (the OOM error's own suggestion). Must
    # be set before torch/CUDA initializes, i.e. before importing main -> torch.
    # Set unconditionally (not setdefault): the container starts with a clean env,
    # and this is load-bearing enough for OOM-avoidance that a stray empty value
    # in the env shouldn't be allowed to silently disable it.
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import glob

    import main

    # Only resume if a checkpoint actually exists on the volume, else HF errors.
    resume_ckpt = False
    if resume:
        ckpts = glob.glob(os.path.join(OUTPUT_DIR, "checkpoint-*"))
        if ckpts:
            resume_ckpt = True
            print(f"Resuming from latest of {len(ckpts)} checkpoint(s) in {OUTPUT_DIR}")
        else:
            print(f"--resume set but no checkpoint in {OUTPUT_DIR}; starting fresh")

    out = main.run_training(
        output_dir=OUTPUT_DIR,
        smoke=smoke,
        data_path=data_path,
        eval_data_path=eval_path,
        max_steps=(max_steps or None),  # 0 -> unset (one full epoch)
        resume=resume_ckpt,
    )
    checkpoints.commit()          # flush the volume so the checkpoint is durable
    print(f"Saved to volume 'grpo-checkpoints' at {out}")


@app.local_entrypoint()
def cli(smoke: bool = False, max_steps: int = 0, resume: bool = False):
    # Point the run at the shipped corpus if it was built; else fall back to the
    # built-in placeholder tasks so a bare `modal run` still exercises the wiring.
    data_path = f"/root/{DATA_FILE}" if os.path.exists(DATA_FILE) else None
    eval_path = f"/root/{EVAL_FILE}" if os.path.exists(EVAL_FILE) else None
    # spawn (not remote): submit the job and return immediately instead of
    # streaming for hours. With `modal run --detach` the job then runs on Modal
    # independently -- your shell prompt returns in seconds and the laptop can
    # turn off. Without --detach the ephemeral app (and the job) stops when this
    # entrypoint returns, so --detach is required for fire-and-forget.
    call = train.spawn(
        smoke=smoke, data_path=data_path, eval_path=eval_path,
        max_steps=max_steps, resume=resume,
    )
    print(f"Submitted training job (call id: {call.object_id}).")
    print("Running on Modal -- safe to close your laptop if you used --detach.")
    print("Monitor: https://modal.com/apps  |  logs: modal app logs self-learner-grpo")
