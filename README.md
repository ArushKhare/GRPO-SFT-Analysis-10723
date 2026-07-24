# GRPO Code-Agent Fine-Tuning

Fine-tune a code LLM with **GRPO** (Group Relative Policy Optimization) using
*execution feedback* as the reward: the model writes Python, the code is run
against hidden test cases, and the fraction of tests it passes is the reward
signal. No human preference labels — correctness is graded by actually running
the code.

Base model: **`Qwen/Qwen2.5-Coder-7B-Instruct`**, adapted with LoRA. Training
runs on a single H100 via [Modal](https://modal.com); rollouts use vLLM.

On 300 held-out problems the GRPO adapter lifts pass-rate from **35.9% → 43.5%**
(+7.6 pts), with the biggest gains on `call`-style and introductory-difficulty
tasks. Full breakdown in [`TRAINING_REPORT.md`](TRAINING_REPORT.md).

## How it works

```
build_corpus.py  →  train_tasks.jsonl / eval_tasks.jsonl   (curate + verify tasks)
        │
        ▼
main.py + llm.py  →  GRPO training loop + reward function    (run on Modal H100)
        │                 reward = fraction of tests passed
        ▼
grpo_qwen2p5_coder_7b/   →  LoRA adapter + checkpoints
        │
        ▼
modal_infer.py / infer.py  →  inference + full-corpus eval
```

Each task is one of two styles, scored differently by `tools.py`:
- **call** — model writes a bare function; graded by importing and calling it.
- **stdio** — model writes a full program; graded by feeding `stdin` and
  comparing `stdout` (whitespace/numeric-tolerant).

## Files

| File | Purpose |
|---|---|
| `build_corpus.py` | Curate a verified coding corpus from public datasets (APPS, MBPP+, CodeContests) |
| `llm.py` | Model choice, LoRA config, GRPO hyperparameters |
| `main.py` | Training launcher: dataset shaping, reward function, GRPO loop |
| `tools.py` | Runs candidate code against tests (call- and stdio-style) with timeouts |
| `modal_train.py` | Launch training on a Modal H100 GPU (vLLM rollouts) |
| `modal_infer.py` | Inference / full-corpus eval on a Modal GPU |
| `infer.py` | Local inference (needs ~15GB+ RAM for the 7B model) |
| `TRAINING_REPORT.md` | Full method + results write-up |

## Setup

```bash
pip install -r requirements.txt
pip install modal                      # for GPU training/inference
modal setup                            # authenticate this machine

# Hugging Face token (needed to download the base model)
echo "HF_TOKEN=hf_your_token_here" > .env          # local runs
modal secret create huggingface HF_TOKEN=hf_your_token_here   # Modal runs
```

> `.env` holds your HF token and is git-ignored — never commit it.

## Usage

```bash
# 1. Build the corpus
python build_corpus.py --sources apps,mbpp --n-train 3000 --n-eval 300

# 2. Train on Modal (detached so it survives your laptop disconnecting)
modal run --detach modal_train.py

# Quick local wiring check without a GPU
python main.py --smoke

# 3. Pull the trained adapter back down
modal volume get grpo-checkpoints /grpo_qwen2p5_coder_7b ./grpo_qwen2p5_coder_7b

# 4. Try it / evaluate
python infer.py "Write a function `add(a, b)` that returns a + b."
modal run --detach modal_infer.py --eval-data eval_tasks.jsonl   # full-corpus pass-rate
```

## Notes

- Trained weights/checkpoints, the generated corpus, and eval JSON reports are
  git-ignored — they're reproducible from the scripts above.
- `tools.py` runs generated code in a subprocess with a timeout, which bounds
  runaway loops but is **not** a security sandbox. Don't point it at untrusted
  code without real isolation (containers / gVisor / nsjail).
