"""Shared T4-first training configuration (used identically on local 3070 and Colab T4)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

# Pinned Qwen2.5-VL resolution: 256 merged visual tokens per image (16x16 grid @ 28px stride = 448x448).
# At N=10 images, total sequence length stays ~2.8k tokens — safe on 8 GB RTX 3070 & 16 GB Colab T4.
PINNED_TOKENS_PER_IMAGE = 256
PINNED_PIXELS = PINNED_TOKENS_PER_IMAGE * 28 * 28  # 200,704

# Explicit LLM-only LoRA targets (vision encoder + multimodal merger frozen by default)
LLM_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

ArmName = Literal[
    "model_a_interleaved_indexed",
    "model_b_batched_indexed",
    "model_c_interleaved_unindexed",
    # Backward-compatible aliases
    "model_a_interleaved",
    "model_b_batched",
]


class TrainConfig(BaseModel):
    """Single source of truth for all controlled training arms."""

    model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    arm_name: ArmName = "model_a_interleaved_indexed"
    layout: Literal["interleaved", "batched_prefix"] = "interleaved"
    indexing: Literal["none", "explicit_tags"] = "explicit_tags"
    rendition_profile: str = "max1568_rgb_q85_whitebg"

    # Pinned dynamic resolution for Qwen2.5-VL AutoProcessor
    min_pixels: int = PINNED_PIXELS
    max_pixels: int = PINNED_PIXELS
    expected_tokens_per_image: int = PINNED_TOKENS_PER_IMAGE

    # T4-safe precision & quantization (Turing sm_75 has no native bf16 or flash_attn_2)
    quantize: Literal["4bit", "none"] = "4bit"
    dtype: Literal["fp16", "bf16"] = "fp16"
    attn_implementation: Literal["sdpa", "eager"] = "sdpa"
    gradient_checkpointing: bool = True

    # LoRA & freezing policy (strictly identical across all arms)
    freeze_vision_encoder: bool = True
    freeze_merger: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = Field(default_factory=lambda: list(LLM_LORA_TARGET_MODULES))

    # Optimization (T4 16 GB tuned: batch=1 + grad_accum=8 = effective batch 8)
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    num_epochs: int = 2
    max_steps: int = -1
    grad_accum_steps: int = 8
    max_grad_norm: float = 1.0
    seed: int = 42
    save_steps: int = 50
    log_steps: int = 10

    # Paths
    dataset_path: Path = Path("benchmarks/datasets/t4_massive/train.jsonl")
    data_dir: Path = Path("data")
    output_dir: Path = Path("runs/t4_exp/model_a_interleaved_indexed")

    def config_hash(self) -> str:
        canonical = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def preset_for_arm(
    arm: ArmName,
    *,
    dataset_path: Path,
    data_dir: Path,
    output_root: Path,
    unfreeze_merger: bool = False,
    **overrides,
) -> TrainConfig:
    """Build matched, controlled configs for the 3 training arms."""
    if arm in ("model_a_interleaved_indexed", "model_a_interleaved"):
        layout: Literal["interleaved", "batched_prefix"] = "interleaved"
        indexing: Literal["none", "explicit_tags"] = "explicit_tags"
    elif arm in ("model_b_batched_indexed", "model_b_batched"):
        # P0 fix: Batched control ALWAYS uses explicit_tags so references are 100% unambiguous at N=2..10
        layout = "batched_prefix"
        indexing = "explicit_tags"
    elif arm == "model_c_interleaved_unindexed":
        # Pure positional adjacency arm (no explicit tags)
        layout = "interleaved"
        indexing = "none"
    else:
        raise ValueError(f"Unknown arm: {arm}")

    return TrainConfig(
        arm_name=arm,
        layout=layout,
        indexing=indexing,
        freeze_merger=not unfreeze_merger,
        dataset_path=dataset_path,
        data_dir=data_dir,
        output_dir=output_root / arm,
        **overrides,
    )
