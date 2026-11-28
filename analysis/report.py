"""
analysis/report.py -- turn the raw Modal outputs into the report tables.

  modal volume get grpo-course / results/raw      # pull everything once
  python analysis/report.py --raw results/raw --out results

Writes results/REPORT.md (+ figures/*.png). Every number is recomputed from
per-completion records; nothing is copied from logs by hand.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import statistics
from collections import Counter, defaultdict

H100_USD_PER_HOUR = 3.9492
METHODS = [("base", "Base (frozen)"), ("sft", "SFT-LoRA"), ("grpo_frac", "GRPO-LoRA")]
ABLATIONS = [("grpo_frac", "GRPO, fractional reward"), ("grpo_binary", "GRPO, binary reward"),
             ("grpo_frac_filter", "GRPO, fractional + difficulty filter")]
FAILURES = ["empty", "format", "syntax", "signature", "timeout", "runtime", "wrong_output"]


def load_jsonl(p):
    with open(p) as fh:
        return [json.loads(x) for x in fh if x.strip()]


def test_records(raw, run):
    p = (f"{raw}/eval/base/test/base.records.jsonl" if run == "base"
         else f"{raw}/eval/{run}/test/selected.records.jsonl")
    if not os.path.exists(p):
        return None
    by = defaultdict(list)
    for r in load_jsonl(p):
        by[r["task_id"]].append(r)
    return {t: {"strict": statistics.mean(x["strict"] for x in rs),
                "frac": statistics.mean(x["pass_frac"] for x in rs),
                "task_type": rs[0]["task_type"], "difficulty": rs[0]["difficulty"],
                "statuses": [x["status"] for x in rs]} for t, rs in by.items()}


def seed_runs(raw, run):
    """[run, run_seed43, ...] that have test records (seed 42 is the unsuffixed run)."""
    if run == "base":
        return ["base"] if test_records(raw, "base") else []
    found = [run] if test_records(raw, run) else []
    for p in sorted(glob.glob(f"{raw}/eval/{run}_seed*/test/selected.records.jsonl")):
        found.append(p.split("/eval/")[1].split("/")[0])
    return found


def pooled_records(raw, run):
    """Per-problem scores averaged over all available seeds (greedy eval per seed)."""
    runs = seed_runs(raw, run)
    if not runs:
        return None, []
    per = [test_records(raw, r) for r in runs]
    ids = set(per[0])
    for p in per[1:]:
        ids &= set(p)
    out = {}
    for t in ids:
        out[t] = {"strict": statistics.mean(p[t]["strict"] for p in per),
                  "frac": statistics.mean(p[t]["frac"] for p in per),
                  "task_type": per[0][t]["task_type"], "difficulty": per[0][t]["difficulty"],
                  "statuses": [s for p in per for s in p[t]["statuses"]]}
    return out, [(r, statistics.mean(v["strict"] for v in p.values()),
                  statistics.mean(v["frac"] for v in p.values())) for r, p in zip(runs, per)]


def boot_ci(vals, B=10_000, seed=0):
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return means[int(0.025 * B)], means[int(0.975 * B) - 1]


def fmt_ci(m, ci, pct=True):
    k = 100 if pct else 1
    return f"{m * k:.1f} [{ci[0] * k:.1f}, {ci[1] * k:.1f}]"


def paired(a, b, key):
    ids = sorted(set(a) & set(b))
    d = [b[t][key] - a[t][key] for t in ids]
    return statistics.mean(d), boot_ci(d), ids


def zero_var(raw, run):
    p = f"{raw}/runs/{run}/log_history.json"
    if not os.path.exists(p):
        return None
    v = [e["frac_reward_zero_std"] for e in json.load(open(p)) if "frac_reward_zero_std" in e]
    return statistics.mean(v) if v else None


def compute_hours(raw):
    per = defaultdict(float)
    for p in glob.glob(f"{raw}/compute/*.json"):
        r = json.load(open(p))
        if r.get("gpu"):
            per[r["job"]] += r["wall_s"] / 3600
    return dict(per)


def plot_training(raw, out):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    keys = [("reward", "train reward"), ("frac_reward_zero_std", "zero-variance groups"),
            ("kl", "KL"), ("entropy", "entropy"), ("completions/mean_length", "completion length")]
    runs = [r for r, _ in ABLATIONS if os.path.exists(f"{raw}/runs/{r}/log_history.json")]
    if not runs:
        return []
    os.makedirs(f"{out}/figures", exist_ok=True)
    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.2))
    for run in runs:
        logs = [e for e in json.load(open(f"{raw}/runs/{run}/log_history.json")) if "reward" in e]
        for ax, (k, title) in zip(axes, keys):
            ax.plot([e["step"] for e in logs], [e.get(k) for e in logs], label=run, linewidth=1)
            ax.set_title(title)
            ax.set_xlabel("step")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    path = f"{out}/figures/training_curves.png"
    fig.savefig(path, dpi=150)
    return [path]


def main(raw, out):
    os.makedirs(out, exist_ok=True)
    L = ["# Results (auto-generated by analysis/report.py)\n"]
    recs, per_seed = {}, {}
    for r, _ in METHODS + ABLATIONS:
        recs[r], per_seed[r] = pooled_records(raw, r)

    # ---- split summary
    sp = f"{raw}/splits/split_summary.json"
    if os.path.exists(sp):
        s = json.load(open(sp))
        L.append("## Data\n")
        L.append(f"APPS train rows {s['apps_rows']} -> verified {s['verified']} -> deduplicated "
                 f"{s['after_dedup']}. MBPP+ audit: {s['mbpp_plus_audit']}. Splits disjoint: {s['disjoint']}.\n")
        L.append("| split | n | cells | hash digest |\n|---|---|---|---|")
        for k, v in s["splits"].items():
            L.append(f"| {k} | {v['n']} | {v['cells']} | `{v['hash_digest'][:16]}` |")
        L.append("")

    # ---- Table 1
    L.append("## Table 1: main results (APPS test, greedy, 95% bootstrap CI over problems)\n")
    L.append("Trained methods: per-problem scores are averaged over training seeds before "
             "bootstrapping; the per-seed column lists each seed's pass@1.\n")
    L.append("| Evaluation set | Method | Strict pass@1 (%) | Mean test fraction (%) | seeds: pass@1 per seed (sd) |\n|---|---|---|---|---|")
    L.append("| MBPP+ | Qwen2.5-Coder-7B-Instruct, published | 71.7 | n/a | |")
    L.append("| Mixed 300 | Base, preliminary public pipeline | n/a | 35.9 | |")
    for run, label in METHODS:
        r = recs[run]
        if r is None:
            L.append(f"| APPS test | {label} | not run | not run | |")
            continue
        st = [v["strict"] for v in r.values()]
        fr = [v["frac"] for v in r.values()]
        ps = per_seed[run]
        seeds_txt = " / ".join(f"{100 * p:.1f}" for _, p, _ in ps)
        if len(ps) > 1:
            seeds_txt += f" (sd {100 * statistics.stdev(p for _, p, _ in ps):.1f})"
        L.append(f"| APPS test (n={len(r)}) | {label} | {fmt_ci(statistics.mean(st), boot_ci(st))} | "
                 f"{fmt_ci(statistics.mean(fr), boot_ci(fr))} | {len(ps)}: {seeds_txt} |")
    for run, label in METHODS:
        names = seed_runs(raw, run) or [run]
        ms = [json.load(open(f"{raw}/mbpp/{n}_summary.json")) for n in names
              if os.path.exists(f"{raw}/mbpp/{n}_summary.json")]
        if ms:
            plus = [m["mbpp_plus_pass@1"] for m in ms]
            base = [m["mbpp_base_pass@1"] for m in ms]
            L.append(f"| MBPP+ (n={ms[0]['n']}) | {label}, our run | {100 * statistics.mean(plus):.1f} "
                     f"(MBPP base tests: {100 * statistics.mean(base):.1f}) | n/a | {len(ms)}: "
                     + " / ".join(f"{100 * p:.1f}" for p in plus) + " |")
    L.append("")

    # ---- paired comparisons
    pairs = [("base", "sft"), ("base", "grpo_frac"), ("sft", "grpo_frac"),
             ("grpo_frac", "grpo_binary"), ("grpo_frac", "grpo_frac_filter")]
    L.append("## Paired comparisons (B minus A, APPS test)\n")
    L.append("Scores are seed-averaged per problem; wins/losses count problems where B's "
             "seed-averaged strict score is higher/lower than A's.\n")
    L.append("| A | B | Δ pass@1 (pts) | Δ mean frac (pts) | B wins / A wins (strict) | full→partial regressions | Δ pass@1 per B seed |")
    L.append("|---|---|---|---|---|---|---|")
    for a, b in pairs:
        if recs.get(a) is None or recs.get(b) is None:
            continue
        A, a_label = recs[a], a
        if b in ("grpo_binary", "grpo_frac_filter"):
            # ablations are single-seed (42): compare against seed-42 GRPO only
            A, a_label = test_records(raw, a), f"{a} (seed 42)"
        B = recs[b]
        m1, c1, ids = paired(A, B, "strict")
        m2, c2, _ = paired(A, B, "frac")
        wins = sum(B[t]["strict"] > A[t]["strict"] for t in ids)
        losses = sum(B[t]["strict"] < A[t]["strict"] for t in ids)
        reg = sum(A[t]["strict"] == 1 and B[t]["strict"] < 1 and B[t]["frac"] > 0 for t in ids)
        a_mean = statistics.mean(A[t]["strict"] for t in ids)
        per_b = " / ".join(f"{100 * (p - a_mean):+.1f}" for _, p, _ in per_seed[b])
        L.append(f"| {a_label} | {b} | {fmt_ci(m1, c1)} | {fmt_ci(m2, c2)} | {wins} / {losses} | {reg} | {per_b} |")
    L.append("")

    # ---- breakdowns
    L.append("## Pass@1 by format and difficulty (APPS test, %)\n")
    groups = [("task_type", "call"), ("task_type", "stdio"), ("difficulty", "introductory"),
              ("difficulty", "interview"), ("difficulty", "competition")]
    present = [(r, l) for r, l in METHODS + ABLATIONS[1:] if recs.get(r)]
    L.append("| method | " + " | ".join(f"{g} (n)" for _, g in groups) + " |")
    L.append("|---|" + "---|" * len(groups))
    for run, label in present:
        cells = []
        for k, g in groups:
            v = [x["strict"] for x in recs[run].values() if x[k] == g]
            cells.append(f"{100 * statistics.mean(v):.1f} ({len(v)})" if v else "–")
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    L.append("")

    L.append("## Failure categories (share of APPS test completions, %)\n")
    L.append("| method | pass | " + " | ".join(FAILURES) + " |")
    L.append("|---|---|" + "---|" * len(FAILURES))
    for run, label in present:
        c = Counter(s for x in recs[run].values() for s in x["statuses"])
        n = sum(c.values())
        L.append(f"| {label} | {100 * c['pass'] / n:.1f} | " +
                 " | ".join(f"{100 * c[f] / n:.1f}" for f in FAILURES) + " |")
    L.append("")

    # ---- Table 2
    hours = compute_hours(raw)
    L.append("## Table 2: ablations (APPS test)\n")
    L.append("| Training condition | Pass@1 (%) | Zero-var. groups (train mean) | GPU h (train + selection) |")
    L.append("|---|---|---|---|")
    L.append("All rows are seed 42 (ablations were run with one seed).\n")
    for run, label in ABLATIONS:
        r = test_records(raw, run)
        p1 = f"{100 * statistics.mean(v['strict'] for v in r.values()):.1f}" if r else "not run"
        zv = zero_var(raw, run)
        gh = hours.get(f"train-{run}", 0) + hours.get(f"select-{run}", 0)
        L.append(f"| {label} | {p1} | {'%.2f' % zv if zv is not None else '–'} | {gh:.2f} |")
    pr = f"{raw}/probe/probe_stats.json"
    if os.path.exists(pr):
        p = json.load(open(pr))
        L.append(f"\nBase-model probe on train prompts (k=8, T=0.8): zero-variance groups "
                 f"{100 * p['zero_var_fractional']:.1f}% (fractional) vs "
                 f"{100 * p['zero_var_binary']:.1f}% (binary), n={p['n']}.")
    L.append("")

    # ---- data-integrity / incident log
    au = f"{raw}/splits/audit.json"
    L.append("## Integrity checks and incidents\n")
    if os.path.exists(au):
        a = json.load(open(au))
        L.append(f"Split audit (frozen splits): disjoint hashes {a.get('disjoint_hashes')}, no duplicates "
                 f"within splits {a.get('no_dup_within_split')}, all from APPS train {a.get('all_from_apps_train')}; "
                 f"rebuild with fixed loader identical: {a.get('all_identical')}.\n")
    L.append("- APPS parquet mirror listed each train problem twice (all/ + per-difficulty dirs); "
             "hash dedup removed the copies, no APPS test file was read. Loader now reads all/train only.")
    L.append("- First SFT run diverged (NaN gradients from step 5: padded bf16 batches with SDPA); "
             "discarded. SFT now uses batch 1 x 16 accumulation (same effective batch). Its GPU time is "
             "included in the compute table below.")
    L.append("- A preempted orchestrator once retrained seed-42 SFT from scratch (same seed and config; "
             "the completed retrain is the one reported). Orchestrators are now non-preemptible and idempotent.")
    L.append("- TRL 1.7.1 seeds the colocated vLLM with 0 regardless of the training seed. Seed-42 GRPO used "
             "rollout seed 0; seeds 43/44 use rollout seed = training seed.\n")

    # ---- compute
    L.append("## Compute (Modal H100, wall-clock per job)\n")
    L.append("| job | H100 h | est. USD |\n|---|---|---|")
    for j, h in sorted(hours.items()):
        L.append(f"| {j} | {h:.2f} | {h * H100_USD_PER_HOUR:.2f} |")
    tot = sum(hours.values())
    L.append(f"| **total** | **{tot:.2f}** | **{tot * H100_USD_PER_HOUR:.2f}** |\n")
    L.append("Estimates use $3.9492/H100-hour and exclude CPU/storage; replace with the Modal bill.\n")

    for f in plot_training(raw, out):
        L.append(f"![training curves]({os.path.relpath(f, out)})\n")

    with open(f"{out}/REPORT.md", "w") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    main(a.raw, a.out)
