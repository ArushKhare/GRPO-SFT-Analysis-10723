"""
main.py

Training launcher: load the HF token, build the model + dataset + reward, and
run GRPO. Everything model/hyperparameter-related lives in llm.py; the code
execution + scoring lives in tools.py. This file just wires them together.

Usage:
    export HF_TOKEN=...            # or put it in self_learner/.env
    python main.py                 # full run with defaults from llm.py
    python main.py --smoke         # tiny/fast config to check the wiring

The .env is loaded first so HF_TOKEN (and any HF_* vars) are visible to
transformers/huggingface_hub before the model is fetched.
"""

import argparse
import json
import re

from dotenv import load_dotenv

load_dotenv()  # reads self_learner/.env if present; real env vars still win

import llm
import tools

# --------------------------------------------------------------------------
# Dataset. A real corpus is loaded from JSONL via --data (see build_corpus.py);
# these placeholder call-based tasks are the built-in fallback so `--smoke` runs
# end-to-end without a corpus. The unified row schema is:
#   task_type:   "call" | "stdio"
#   instruction: problem statement (becomes the user turn)
#   func_name:   name to call for "call" tasks (null/"" for "stdio")
#   tests:       JSON-encoded string of test cases --
#                  call:  [{"args": [...], "expected": <value>}]
#                  stdio: [{"stdin": "...", "expected_stdout": "..."}]
# tests is JSON-encoded so Arrow doesn't try to unify heterogeneous expected
# types (int/bool/str/list) across rows; the reward decodes it back.
# --------------------------------------------------------------------------

# Two prompt styles: call-based problems want a bare function we can import and
# call; stdio problems want a full program that reads stdin / prints stdout. The
# reward scores each style differently (see tools.run_task), so the prompt has to
# match the task type or the model can't produce scorable output.
SYSTEM_PROMPT_CALL = (
    "You are a Python coding assistant. Respond with a single Python function "
    "in a ```python code block. Write only the function, no explanation."
)
SYSTEM_PROMPT_STDIO = (
    "You are a Python coding assistant. Write a complete Python program that "
    "reads from standard input and prints the answer to standard output. "
    "Respond with a single ```python code block, no explanation."
)

TASKS = [
    {
        "instruction": "Write a function `add(a, b)` that returns the sum of a and b.",
        "func_name": "add",
        "tests": [{"args": [1, 2], "expected": 3}, {"args": [-4, 4], "expected": 0}],
    },
    {
        "instruction": "Write a function `is_even(n)` that returns True if n is even.",
        "func_name": "is_even",
        "tests": [{"args": [2], "expected": True}, {"args": [3], "expected": False}],
    },
    {
        "instruction": "Write a function `reverse(s)` that returns the string s reversed.",
        "func_name": "reverse",
        "tests": [{"args": ["abc"], "expected": "cba"}, {"args": [""], "expected": ""}],
    },
    {
        "instruction": "Write a function `factorial(n)` that returns n! (0! == 1).",
        "func_name": "factorial",
        "tests": [{"args": [0], "expected": 1}, {"args": [5], "expected": 120}],
    },
]


def build_dataset(data_path=None, seed=42):
    """Load the task corpus and shape it for GRPO.

    data_path: JSONL file with the unified row schema above. When None, falls
    back to the built-in TASKS so the pipeline runs without a corpus.
    """
    from datasets import Dataset, load_dataset

    if data_path:
        ds = load_dataset("json", data_files=data_path, split="train")
    else:
        ds = Dataset.from_list(
            [
                {
                    "task_type": "call",
                    "instruction": task["instruction"],
                    "func_name": task["func_name"],
                    "tests": json.dumps(task["tests"]),
                }
                for task in TASKS
            ]
        )

    def to_row(row):
        system = SYSTEM_PROMPT_STDIO if row["task_type"] == "stdio" else SYSTEM_PROMPT_CALL
        return {
            "prompt": [
                {"role": "system", "content": system},
                {"role": "user", "content": row["instruction"]},
            ],
            "task_type": row["task_type"],
            "func_name": row["func_name"] or "",  # "" for stdio; unused there
            "tests": row["tests"],                # already a JSON string
        }

    # Shuffled so step-capped training (max_steps << full epoch) sees a
    # representative slice rather than the corpus in file order.
    return ds.map(to_row, remove_columns=ds.column_names).shuffle(seed=seed)


# --------------------------------------------------------------------------
# Reward. GRPO calls this once per group, passing `completions` plus each extra
# dataset column (`task_type`, `func_name`, `tests`) as an aligned list of kwargs.
# We extract the code from each completion, run it against its tests in a
# subprocess (call- or stdio-style, per task_type), and return the fraction of
# tests passed as the reward.
# --------------------------------------------------------------------------

_CODE_BLOCK = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)


def _completion_text(completion) -> str:
    """Completions may be plain strings or chat-style [{'role','content'}]."""
    if isinstance(completion, str):
        return completion
    return "".join(msg.get("content", "") for msg in completion)


def _extract_code(text: str) -> str:
    blocks = _CODE_BLOCK.findall(text)
    return blocks[-1].strip() if blocks else text.strip()


def reward_tests_passed(completions, task_type, func_name, tests, **kwargs) -> list[float]:
    rewards = []
    for completion, ttype, name, cases in zip(completions, task_type, func_name, tests):
        code = _extract_code(_completion_text(completion))
        try:
            out = tools.run_task(code, ttype, name or None, json.loads(cases), timeout_s=5.0)
        except Exception:
            rewards.append(0.0)  # a broken candidate/test never aborts training
            continue
        results = out["results"]
        if out["error"] or not results:
            rewards.append(0.0)
        else:
            rewards.append(sum(r["passed"] for r in results) / len(results))
    return rewards


def run_training(model=None, output_dir=None, smoke=False, data_path=None,
                 eval_data_path=None, max_steps=None, resume=False):
    """Build model + dataset + reward and run GRPO. Callable from the CLI or
    from a remote launcher (e.g. Modal) without going through argparse.

    resume: True (auto-find the latest checkpoint in output_dir) or a checkpoint
    path, to continue an interrupted run instead of starting over.
    """
    model_name = model or llm.MODEL_NAME

    # Imported lazily so --help works without the heavy ML stack installed.
    import math

    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import GRPOTrainer

    class EpochPrinter(TrainerCallback):
        """Announce each completed epoch, how many remain, and the latest
        held-out eval reward (mean fraction of tests passed = pass-rate)."""

        @staticmethod
        def _latest_eval(state):
            # Scan logs newest-first for whatever eval reward key TRL emitted.
            for entry in reversed(state.log_history):
                for key in ("eval_reward", "eval_rewards/reward_tests_passed/mean"):
                    if key in entry:
                        return entry[key]
            return None

        def on_epoch_end(self, args, state, control, **kwargs):
            done = int(round(state.epoch))
            # Derive total epochs from steps so it's right whether the run is
            # bounded by num_train_epochs or by max_steps.
            steps_per_epoch = state.global_step / state.epoch if state.epoch else state.global_step
            total = math.ceil(state.max_steps / steps_per_epoch) if steps_per_epoch else done
            eval_reward = self._latest_eval(state)
            eval_str = (
                f" | eval pass-rate: {eval_reward:.1%}" if eval_reward is not None
                else " | eval pass-rate: n/a"
            )
            print(
                f"\n===== Epoch {done}/{total} complete "
                f"(step {state.global_step}/{state.max_steps}){eval_str} =====\n",
                flush=True,
            )

    overrides = {}
    if output_dir:
        overrides["output_dir"] = output_dir
    if max_steps is not None:
        overrides["max_steps"] = max_steps  # cap run length (roughly 1 prompt/step here)
    if smoke:
        overrides.update(num_generations=2, max_completion_length=256, max_steps=2)

    # Held-out eval slice: GRPO runs the reward on these prompts so you can watch
    # pass-rate trend up rather than guessing from the training reward curve.
    eval_dataset = None
    if eval_data_path:
        eval_dataset = build_dataset(eval_data_path)
        overrides.setdefault("eval_strategy", "steps")
        # 500 (not 200): eval generates over the whole held-out set, which is slow
        # on a 7B model -- fewer eval rounds keeps the run from being eval-bound.
        overrides.setdefault("eval_steps", 500)
    config = llm.build_grpo_config(**overrides)

    # Decoder-only models must pad on the left so generation continues from the
    # real last token rather than trailing pad tokens.
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    # Load in bf16, not the fp32 default: a 7B model in fp32 is ~28GB of weights,
    # which together with vLLM's colocate reservation OOMs an 80GB H100. bf16
    # halves it to ~14GB. import torch here (lazy, like the rest of the ML stack).
    import torch

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,  # `torch_dtype` was renamed to `dtype` in recent transformers
        # Materialize weights straight into their final buffers instead of the
        # default load-then-copy, which briefly doubles memory during load.
        low_cpu_mem_usage=True,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_tests_passed,
        args=config,
        train_dataset=build_dataset(data_path),
        eval_dataset=eval_dataset,
        peft_config=llm.LORA_CONFIG,
        callbacks=[EpochPrinter()],
    )
    trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_model(config.output_dir)
    print(f"Done. Saved to {config.output_dir}")
    return config.output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="GRPO training launcher")
    parser.add_argument("--model", default=llm.MODEL_NAME, help="HF model id or local path")
    parser.add_argument("--output-dir", default=None, help="override GRPOConfig output_dir")
    parser.add_argument(
        "--data",
        default=None,
        help="JSONL task corpus (see build_corpus.py); omit to use built-in placeholder tasks",
    )
    parser.add_argument(
        "--eval-data",
        default=None,
        help="optional held-out JSONL slice to evaluate pass-rate during training",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="cap the number of optimizer steps (~1 prompt/step); omit for one full epoch",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume from the latest checkpoint in output_dir instead of starting over",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="tiny/fast settings to verify the pipeline runs",
    )
    args = parser.parse_args()
    run_training(
        model=args.model,
        output_dir=args.output_dir,
        smoke=args.smoke,
        data_path=args.data,
        eval_data_path=args.eval_data,
        max_steps=args.max_steps,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
