"""Layout-agnostic canonical IR for multimodal prompts and experiment configs."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field


class TextPart(BaseModel):
    """A plain text segment preserving explicit paragraph breaks (e.g. \\n\\n)."""

    type: Literal["text"] = "text"
    text: str


class AssetPart(BaseModel):
    """Reference to an immutable raw asset stored by SHA-256 hash."""

    type: Literal["asset"] = "asset"
    asset_id: str = Field(..., min_length=8, description="SHA-256 hex digest of raw bytes")
    modality: Literal["image", "pdf", "text_file"] = "image"
    fallback_text: str = Field(
        default="this image",
        description="Grammatical placeholder used when layout is batched and indexing is none.",
    )
    label: str | None = Field(default=None, description="Optional human-readable filename/note.")


PromptPart = Annotated[Union[TextPart, AssetPart], Field(discriminator="type")]


class Turn(BaseModel):
    """A single layout-agnostic turn in a conversation."""

    turn_id: str
    role: Literal["system", "user", "assistant"] = "user"
    parts: list[PromptPart]


class Conversation(BaseModel):
    """Multi-turn conversation IR with deterministic hashing."""

    conversation_id: str
    turns: list[Turn]

    def ir_hash(self) -> str:
        canonical = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class CompileConfig(BaseModel):
    """Experimental layout condition applied strictly at dispatch time."""

    layout: Literal["interleaved", "batched_prefix", "batched_suffix"] = "interleaved"
    indexing: Literal["none", "explicit_tags"] = "none"
    rendition_profile: str = "max1568_rgb_q85_whitebg"
    permutation_seed: int | None = None
    reverse_order: bool = False
    tag_template: str = "[IMG_{n}]"

    def config_hash(self) -> str:
        canonical = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class CompiledTextPart(BaseModel):
    type: Literal["text"] = "text"
    text: str


class CompiledAssetPart(BaseModel):
    type: Literal["asset"] = "asset"
    asset_id: str
    modality: Literal["image", "pdf", "text_file"] = "image"
    ordinal: int
    tag: str | None = None


CompiledPart = Annotated[Union[CompiledTextPart, CompiledAssetPart], Field(discriminator="type")]


class CompiledTurn(BaseModel):
    turn_id: str
    role: Literal["system", "user", "assistant"]
    parts: list[CompiledPart]
    permutation_map: dict[str, str] = Field(
        default_factory=dict,
        description="Maps original slot ordinal (str) -> asset_id placed in that slot.",
    )
    slot_to_original_index: list[int] = Field(
        default_factory=list,
        description="If permuted, slot i holds the asset originally at index slot_to_original_index[i].",
    )
