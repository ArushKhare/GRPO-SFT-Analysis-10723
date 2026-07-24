"""
llm.py

Model choice, LoRA config, and GRPO training hyperparameters. Kept separate
from agent.py so you can swap models/hyperparameters without touching the
environment or reward logic.

Requires: pip install trl peft transformers datasets --break-system-packages
(add vllm too if you set use_vllm=True below -- strongly recommended once
you move past a smoke test, since HF `generate()` is slow for multi-turn
rollouts with several tool calls per episode).
"""

import torch
from peft import LoraConfig
from trl import GRPOConfig

# vLLM only runs on CUDA. Auto-detect so the same config smoke-tests on a Mac
# (MPS/CPU -> HF generate) and turns vLLM on automatically on a GPU box (Modal).
_HAS_CUDA = torch.cuda.is_available()

# 7B is the sweet spot for GRPO on a single H100: strong enough to actually solve
# a chunk of the corpus (dense gradient, low frac_reward_zero_std) while still
# fitting twice in 80GB (trainer copy + vLLM rollout copy in colocate mode).
# 0.5B was too weak (90% zero-gradient groups); 32B needs multi-GPU.
MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"

LORA_CONFIG = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
)


def build_grpo_config(**overrides) -> GRPOConfig:
    """Central place for training hyperparameters.

    Defaults here favor a single consumer/free-tier GPU smoke test. Bump
    num_generations and enable vLLM once you're past correctness-checking.
    """
    defaults = dict(
        output_dir="./grpo_math_agent",
        num_generations=8,          # G in GRPO -- group size per task
        bf16=_HAS_CUDA,             # half-precision training on GPU (fp32 7B OOMs an H100); off on Mac/MPS
        temperature=0.8,
        beta=0.04,                  # KL coefficient against the reference policy
        # max_completion_length covers ALL turns combined (generations + tool
        # results), not one turn -- multi-step tool use eats this budget fast,
        # and code + test-failure feedback tends to run longer than a single
        # calculator round-trip, hence the bigger budget than the math version.
        max_completion_length=2048,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-5,
        # Gradient checkpointing recomputes activations in the backward pass
        # instead of storing them, at ~20-30% step-time cost. ON for 7B: its
        # activations (8 generations x long prompts) are large enough to matter
        # even on an H100. use_reentrant=False is the PEFT/LoRA-safe variant.
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # Training length. GRPO is sample-efficient in unique prompts, so you cap
        # a large corpus with max_steps and sample a shuffled slice rather than
        # doing full passes. -1 means "use num_train_epochs"; set e.g. 2000-4000
        # to cap a few-thousand-example run explicitly.
        num_train_epochs=1,
        max_steps=-1,
        # Checkpoint/logging cadence -- matters on long runs so a crash doesn't
        # lose hours. Checkpoints land under output_dir; keep the last few.
        save_steps=50,               # checkpoint often so an interrupted run loses minimal progress
        save_total_limit=3,
        logging_steps=10,
        log_completions=True,
        use_vllm=_HAS_CUDA,          # vLLM rollouts on GPU; falls back to HF generate on Mac
        vllm_mode="colocate",        # share the training GPU; use "server" if you have a spare one
        # vLLM's colocate reservation. 0.45 (not 0.5) leaves a margin so the
        # training peak -- optimizer step overlapping the KV cache at max
        # completion length -- doesn't tip over 80GB. Raise toward 0.55 only if
        # rollouts are the bottleneck and you have confirmed headroom.
        vllm_gpu_memory_utilization=0.45,
        chat_template_kwargs={"enable_thinking": False},
    )
    defaults.update(overrides)
    return GRPOConfig(**defaults)