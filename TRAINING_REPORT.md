# GRPO Code-Agent Training — Report

Summary of how the training corpus was built, how the model was trained with
GRPO, and how the trained adapter compares against the untrained base model on
held-out coding tasks.

## 1. Model

| | |
|---|---|
| Base model | `Qwen/Qwen2.5-Coder-7B-Instruct` |
| Fine-tuning method | LoRA (r=16, alpha=32, dropout=0.05) on `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Why 7B | Sweet spot for single-GPU GRPO: 0.5B was too weak (~90% of reward groups had zero variance → no gradient signal), 32B needs multi-GPU. 7B fits twice in an 80GB H100 (trainer copy + vLLM rollout copy) while still solving a meaningful chunk of the corpus. |

Source: `llm.py`.

## 2. Data: collection & curation

Built by `build_corpus.py`, which pulls from already-verified public datasets
and normalizes everything into one row schema:

```
{task_type: "call"|"stdio", instruction, func_name, tests, difficulty, source}
```

**Sources used for this corpus:**
- **APPS** (`codeparrot/apps`) — backbone; both call- and stdio-style problems, with native `introductory`/`interview`/`competition` difficulty labels.
- **MBPP+** (`evalplus/mbppplus`) — easy, call-based tier.
- (CodeContests is supported by the script but wasn't part of this build — no `code_contests`-sourced rows appear in the final corpus.)

**Pipeline:** load each source → normalize to the unified schema → **verify**
(run the dataset's own reference solution against the tests we extracted;
drop the task if it doesn't pass — the main quality gate, since it throws out
rows where test parsing went wrong or the expected output was ambiguous) →
dedup by a hash of the normalized instruction → difficulty-balanced sampling →
write disjoint train/eval JSONL files.

Two task styles, scored differently (`tools.py`):
- **call** — model writes a bare function; scored by importing it and calling it directly against `{args, expected}` cases.
- **stdio** — model writes a full program; scored by running it as a subprocess, feeding `stdin`, and comparing `stdout` (whitespace/numeric-tolerant matching).

**Resulting corpus:**

| | train (`train_tasks.jsonl`) | eval (`eval_tasks.jsonl`) |
|---|---|---|
| total | 3,000 | 300 |
| task_type | call 1,615 / stdio 1,385 | call 207 / stdio 93 |
| difficulty | introductory 1,651 / interview 1,063 / competition 286 | introductory 209 / interview 74 / competition 17 |
| source | apps 2,791 / mbpp+ 209 | apps 258 / mbpp+ 42 |

Train and eval are disjoint samples from the same verified pool, so the eval
set measures generalization to unseen problems, not memorized training rows.

## 3. GRPO training approach

Trained with TRL's `GRPOTrainer` (`main.py`, hyperparameters centralized in
`llm.py`), run on a Modal H100 GPU (`modal_train.py`).

| Hyperparameter | Value |
|---|---|
| Group size (`num_generations`) | 8 rollouts sampled per prompt |
| Reward function | fraction of held-out tests passed (0.0–1.0), each test executed in an isolated subprocess with a 5s timeout |
| KL coefficient (`beta`) | 0.04, against the frozen reference policy |
| Sampling temperature | 0.8 |
| Max completion length | 2,048 tokens (covers all turns combined) |
| Learning rate | 1e-5 |
| Batch size | 1 per device × 8 gradient-accumulation steps |
| Precision | bf16 |
| Rollout engine | vLLM, colocated with the trainer on the same GPU (45% GPU memory reservation) |
| Epochs / steps | 1 epoch over the shuffled 3,000-task corpus → 3,000 optimizer steps |
| Checkpointing | every 50 steps, last 3 kept |
| Held-out eval during training | every 500 steps, on the same `eval_tasks.jsonl` slice |

At step 3,000 (end of the epoch), training diagnostics: KL ≈ 0.012, entropy ≈
0.077, and `frac_reward_zero_std` ≈ 0.6–0.7 — meaning by the end, 60–70% of the
8-way reward groups per prompt had identical rewards (no gradient signal),
consistent with the policy converging on much of the training distribution.
TRL's own held-out eval reward at that point was **~40.9%** pass-rate,
in line with the independent post-hoc evaluation below.

## 4. Post-training evaluation methodology

`modal_infer.py` reuses the exact system prompts, code-extraction, and reward
logic from training (`main.py`, `tools.py`) so evaluation is scored identically
to how the reward function scored rollouts during training. For every one of
the 300 held-out `eval_tasks.jsonl` problems: sample one completion
(temperature 0.8, up to 512 new tokens), extract the code block, run it
against that task's tests, and record the fraction passed.

Two full 300-task passes were run this way:
1. **Baseline** — the untrained base model, no LoRA adapter (`--adapter-dir base`).
2. **Trained** — the final GRPO LoRA adapter, `grpo_qwen2p5_coder_7b` (step 3,000).

## 5. Results

| | baseline | trained | Δ |
|---|---|---|---|
| **Overall** (n=300) | 35.9% | 43.5% | **+7.6 pts** |
| call (n=207) | 39.4% | 50.3% | +10.9 pts |
| stdio (n=93) | 28.3% | 28.5% | +0.1 pts |
| introductory (n=209) | 40.4% | 51.2% | +10.8 pts |
| interview (n=74) | 25.7% | 28.4% | +2.7 pts |
| competition (n=17) | 25.5% | 14.5% | −11.0 pts |

Full per-task reports: `eval_baseline.json`, `eval_results_grpo_qwen2p5_coder_7b.json`.

## 6. What the results mean

- **GRPO measurably improved coding accuracy**: +7.6 points overall pass-rate
  on held-out problems the model never trained on, and this matches the
  ~40.9% pass-rate TRL logged from its own held-out eval mid-training — two
  independent measurements agreeing is good evidence the gain is real, not an
  artifact of the evaluation harness.
- **Gains are concentrated where the reward signal was densest**: `call`-style
  and `introductory`-difficulty problems are both the largest slice of the
  training corpus (1,615/3,000 and 1,651/3,000 rows respectively) and the
  easiest to get partial credit on, so they had the most learnable gradient
  during training. That's exactly where the improvement shows up (+10.9 and
  +10.8 points).
- **`stdio` tasks barely moved** (+0.1 pts) — full-program stdin/stdout tasks
  require correct input parsing *and* exact-format output, which likely makes
  partial credit rarer and the reward sparser to learn from, even though
  stdio made up nearly half the training corpus (1,385/3,000).
- **The 17 `competition`-difficulty tasks got worse** (−11.0 pts). The sample
  is small enough (17 tasks) that this could be noise, but it's also
  consistent with the end-of-training diagnostics: as `frac_reward_zero_std`
  climbed toward 70%, the model was increasingly converging on patterns that
  work for easier problems, with less remaining gradient signal to keep
  improving on the hardest tier. Worth revisiting with more competition-tier
  training data or the corpus's difficulty-probe filter (keep only problems
  the base model solves *sometimes*, which maximizes learnable signal) if
  that tier matters for the intended use case.

## 7. Where things live

| File | Purpose |
|---|---|
| `build_corpus.py` | Builds `train_tasks.jsonl` / `eval_tasks.jsonl` from public datasets |
| `llm.py` | Model choice, LoRA config, GRPO hyperparameters |
| `main.py` | Training loop, dataset shaping, reward function |
| `tools.py` | Sandboxed test execution (call- and stdio-style) |
| `modal_train.py` | Launches training on a Modal H100 |
| `modal_infer.py` | Runs inference / full-corpus eval on a Modal GPU (avoids local RAM limits) |
| `infer.py` | Local inference — works, but a 7B model needs ~15GB+ RAM; thrashes on machines with less |
| `grpo_qwen2p5_coder_7b/` | Pulled LoRA adapter + checkpoints (2900/2950/3000) |
| `eval_baseline.json`, `eval_results_grpo_qwen2p5_coder_7b.json` | Full per-task eval reports behind the results table above |
