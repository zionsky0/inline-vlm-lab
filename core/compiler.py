"""2x2 factorial layout compiler with deterministic permutation and empty-part normalization."""

from __future__ import annotations

import random
import re

from core.ir import (
    AssetPart,
    CompileConfig,
    CompiledAssetPart,
    CompiledPart,
    CompiledTextPart,
    CompiledTurn,
    Conversation,
    TextPart,
    Turn,
)


def _normalize_parts(parts: list[CompiledPart]) -> list[CompiledPart]:
    """Merge consecutive text parts and drop empty or whitespace-only text segments."""
    out: list[CompiledPart] = []
    for part in parts:
        if isinstance(part, CompiledTextPart):
            if not part.text or not part.text.strip():
                continue
            if out and isinstance(out[-1], CompiledTextPart):
                out[-1] = CompiledTextPart(text=out[-1].text + part.text)
            else:
                out.append(CompiledTextPart(text=part.text))
        else:
            out.append(part)
    return out


_DEICTIC_END_RE = re.compile(r"\b(this|that|these|those)\s*$", re.IGNORECASE)


def _format_tag(template: str, n: int) -> str:
    return template.format(n=n)


def compile_turn(
    turn: Turn,
    config: CompileConfig,
    *,
    starting_ordinal: int = 1,
) -> CompiledTurn:
    """Compile a single layout-agnostic Turn according to CompileConfig."""
    asset_slots: list[AssetPart] = [p for p in turn.parts if isinstance(p, AssetPart)]
    num_assets = len(asset_slots)

    # Deterministic permutation of asset bindings (controls primacy/recency bias)
    slot_to_original_index = list(range(num_assets))
    if config.reverse_order and num_assets > 1:
        slot_to_original_index.reverse()
    elif config.permutation_seed is not None and num_assets > 1:
        rng = random.Random(config.permutation_seed)
        rng.shuffle(slot_to_original_index)

    permuted_assets = [asset_slots[i] for i in slot_to_original_index]
    permutation_map = {
        str(starting_ordinal + slot_idx): asset.asset_id
        for slot_idx, asset in enumerate(permuted_assets)
    }

    compiled: list[CompiledPart] = []

    if config.layout == "interleaved":
        slot_idx = 0
        for part in turn.parts:
            if isinstance(part, TextPart):
                compiled.append(CompiledTextPart(text=part.text))
            else:
                asset = permuted_assets[slot_idx]
                ordinal = starting_ordinal + slot_idx
                tag = _format_tag(config.tag_template, ordinal) if config.indexing == "explicit_tags" else None
                if tag is not None:
                    compiled.append(CompiledTextPart(text=f" {tag} "))
                compiled.append(
                    CompiledAssetPart(
                        asset_id=asset.asset_id,
                        modality=asset.modality,
                        ordinal=ordinal,
                        tag=tag,
                    )
                )
                slot_idx += 1
    else:
        # Build batched asset block (prefix or suffix)
        batched_block: list[CompiledPart] = []
        for slot_idx, asset in enumerate(permuted_assets):
            ordinal = starting_ordinal + slot_idx
            tag = _format_tag(config.tag_template, ordinal) if config.indexing == "explicit_tags" else None
            if tag is not None:
                batched_block.append(CompiledTextPart(text=f"{tag} "))
            batched_block.append(
                CompiledAssetPart(
                    asset_id=asset.asset_id,
                    modality=asset.modality,
                    ordinal=ordinal,
                    tag=tag,
                )
            )
            if tag is not None:
                batched_block.append(CompiledTextPart(text="\n"))

        # Build prose block preserving grammatical syntax
        text_block: list[CompiledPart] = []
        slot_idx = 0
        for part in turn.parts:
            if isinstance(part, TextPart):
                text_block.append(CompiledTextPart(text=part.text))
            else:
                ordinal = starting_ordinal + slot_idx
                if config.indexing == "explicit_tags":
                    tag = _format_tag(config.tag_template, ordinal)
                    text_block.append(CompiledTextPart(text=tag))
                else:
                    # Keep sentence grammatical in unindexed batched control condition
                    fb = part.fallback_text
                    if (
                        fb.lower().startswith("this ")
                        and text_block
                        and isinstance(text_block[-1], CompiledTextPart)
                        and _DEICTIC_END_RE.search(text_block[-1].text)
                    ):
                        fb = fb[5:]
                    text_block.append(CompiledTextPart(text=fb))
                slot_idx += 1

        if config.layout == "batched_prefix":
            compiled = batched_block + text_block
        else:
            if text_block and isinstance(text_block[-1], CompiledTextPart) and not text_block[-1].text.endswith("\n"):
                text_block[-1] = CompiledTextPart(text=text_block[-1].text + "\n")
            compiled = text_block + batched_block

    return CompiledTurn(
        turn_id=turn.turn_id,
        role=turn.role,
        parts=_normalize_parts(compiled),
        permutation_map=permutation_map,
        slot_to_original_index=slot_to_original_index,
    )


def compile_conversation(
    conversation: Conversation,
    config: CompileConfig,
) -> list[CompiledTurn]:
    """Compile all turns with conversation-wide ordinal numbering for cross-turn coreference."""
    next_ordinal = 1
    out: list[CompiledTurn] = []
    for turn in conversation.turns:
        compiled = compile_turn(turn, config, starting_ordinal=next_ordinal)
        asset_count = sum(1 for p in compiled.parts if isinstance(p, CompiledAssetPart))
        next_ordinal += asset_count
        out.append(compiled)
    return out
