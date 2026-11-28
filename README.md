# Teaching Code Models with Verifiable Rewards (10-723 final project)

Base vs. SFT-LoRA vs. GRPO-LoRA for `Qwen/Qwen2.5-Coder-7B-Instruct` on a
leakage-free APPS split, plus an MBPP+ replication. Implements the protocol in
the midway executive summary (Nov 20, 2026).

Pre-existing code: the attributed starter implementation
(github.com/ArushKhare/GRPO-Code-Agent-Fine-Tuning, commit `52139b6`) lives in
`legacy/` for reference. Its 35.9% mixed-set number is not a course result.

## Results

Full report: [`results/report/REPORT.md`](results/report/REPORT.md) (Tables 1–2,
paired bootstrap CIs, format/difficulty breakdowns, failure categories,
integrity checks, compute). Training curves: `results/report/figures/`.

APPS test (n=510, greedy, strict pass@1, 95% bootstrap CI; SFT/GRPO averaged over seeds 42/43/44):

| Method | APPS pass@1 | per seed | MBPP+ pass@1 |
|---|---|---|---|
| Base (frozen) | 48.0 [43.7, 52.4] | – | 71.2 (published 71.7) |
| SFT-LoRA | 42.7 [38.6, 46.8] | 43.1 / 42.5 / 42.5 | 67.6 |
| GRPO-LoRA | 49.2 [44.9, 53.4] | 49.4 / 49.4 / 48.6 | 71.6 |

- GRPO − SFT: +6.4 pts [+3.0, +9.7]; SFT − base: −5.3 pts [−8.6, −1.9].
- GRPO − base: +1.1 pts [−0.7, +2.9] (positive on every seed, not significant).
- Ablations (seed 42): binary reward and difficulty filter leave pass@1 unchanged; the filter
  cuts zero-variance groups 49% → 18% and uses ~40% less GPU time.
- Compute: 15.5 H100-hours (~$61) including discarded runs.

Raw per-completion records live on the Modal volume `grpo-course` and are not
committed (they contain APPS test content).

## What changed vs. the starter (and why)

| Issue in starter | Fix |
|---|---|
| Corpus sampled MBPP+ test tasks into train/eval (leakage) | APPS **train** split only; MBPP+ prompts hashed and audited for overlap |
| Eval split not stratified; competition tier tiny | val/test stratified by (format, difficulty) with per-cell floors, sampled before train |
| No audit trail | `manifest.jsonl` (every APPS row: hash, parse/verify status, split) + split hash digests |
| Call-format prompts never named the function | function name + APPS starter code appended to the statement |
| Reported mean test fraction only | strict pass@1 primary; mean fraction secondary; paired bootstrap CIs; win/loss |
| One 5 s timeout for all call tests; no memory cap | per-test timeouts, 4 GB address-space cap, process-group kill |
| Sequential HF `generate`, T=0.8 single sample eval | vLLM, greedy, identical prompts/harness for every method |
| No SFT control, no ablations | parameter-matched SFT-LoRA; binary-reward and difficulty-filter GRPO |
| TRL default loss (`dapo`), β default | explicit `loss_type="grpo"`, group-standardized rewards, β=0.04 |

## Files

| File | Role |
|---|---|
| `tools.py` | sandboxed unit-test evaluator + failure categories (shared by everything) |
| `common.py` | model id, LoRA config, prompts, decoding limits |
| `build_splits.py` | leakage-free APPS splits + manifest |
| `train_sft.py` / `train_grpo.py` | SFT-LoRA control / GRPO-LoRA (TRL) |
| `evaluate.py` | vLLM evaluation, base-model difficulty probe |
| `mbpp_eval.py` | MBPP+ replication via EvalPlus |
| `modal_app.py` | every stage as a Modal function; logs compute per job |
| `analysis/report.py` | Tables 1–2, paired bootstrap, failure analysis, GPU-hours |
| `tests/` | evaluator unit tests (`.venv/bin/python -m pytest tests`) |

## Run order

```bash
modal run modal_app.py::build_data                         # CPU, ~15 min
modal run modal_app.py::smoke_gpu                          # 16-prompt GRPO wiring check
modal run modal_app.py::eval_base                          # base on val + test
modal run modal_app.py::mbpp --run base                    # MBPP+ replication
modal run modal_app.py::probe                              # base k=8 on train (filter + zero-var stats)
modal run --detach modal_app.py::train_sft
modal run --detach modal_app.py::train_grpo --name grpo_frac
modal run --detach modal_app.py::train_grpo --name grpo_binary --reward binary
modal run --detach modal_app.py::train_grpo --name grpo_frac_filter --filtered
modal run --detach modal_app.py::select_and_test --run sft  # repeat per run
modal volume get grpo-course / results/raw
python analysis/report.py
```

Checkpoint selection: every saved checkpoint is evaluated greedily on **val**;
the best by mean test fraction (the validation reward) is the only one run on
**test**. MBPP+ is touched only after selection is frozen.

## Settings

LoRA r=16, α=32, dropout 0.05 on q/k/v/o. GRPO: G=8 completions/prompt,
4 prompts/step, lr 1e-5 (constant, 10 warmup steps), T=0.8, β=0.04,
max completion 1024 tokens, one pass over ≤3000 prompts, vLLM colocated on one
H100. SFT: same adapters, 2 epochs, lr 1e-4 cosine, loss on completion only.
Evaluation: greedy, 1024 tokens, per-test 4 s timeout, ≤20 tests/task
(train rewards use ≤8 tests/task).
