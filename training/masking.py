"""Post-processor assistant-only loss masking and visual-token span utilities."""

from __future__ import annotations

from typing import Sequence


def find_subsequence_end(seq: Sequence[int], subseq: Sequence[int]) -> int:
    """Return index immediately after the LAST occurrence of `subseq` in `seq`.

    Raises ValueError if `subseq` is not found.
    """
    n = len(seq)
    m = len(subseq)
    if m == 0 or m > n:
        raise ValueError("Assistant header subsequence not found (empty or longer than sequence).")
    for start in range(n - m, -1, -1):
        if list(seq[start : start + m]) == list(subseq):
            return start + m
    raise ValueError(f"Assistant header token IDs {list(subseq)} not found in input_ids.")


def build_assistant_only_labels(
    input_ids: Sequence[int],
    assistant_header_ids: Sequence[int],
    *,
    pad_token_id: int | None = None,
    image_pad_token_id: int | None = None,
) -> list[int]:
    """Mask all prompt/vision tokens and padding to -100, keeping only assistant answer tokens.

    Runs strictly AFTER `processor()` has expanded `<|image_pad|>` tokens so offsets are exact.
    """
    ans_start = find_subsequence_end(input_ids, assistant_header_ids)
    labels = [-100] * len(input_ids)

    for idx in range(ans_start, len(input_ids)):
        tok = int(input_ids[idx])
        if pad_token_id is not None and tok == pad_token_id:
            continue
        if image_pad_token_id is not None and tok == image_pad_token_id:
            raise AssertionError(
                f"image_pad_token_id ({image_pad_token_id}) found inside assistant answer span at index {idx}."
            )
        labels[idx] = tok

    unmasked = sum(1 for v in labels if v != -100)
    if unmasked <= 0 or unmasked >= len(labels):
        raise AssertionError(
            f"Invalid assistant loss mask: unmasked={unmasked}, total={len(labels)}."
        )
    return labels


def find_visual_token_spans(
    input_ids: Sequence[int],
    image_pad_token_id: int,
) -> list[tuple[int, int]]:
    """Locate contiguous `[start, end)` token spans for each image in `input_ids`."""
    spans: list[tuple[int, int]] = []
    in_span = False
    start = 0
    for idx, tok in enumerate(input_ids):
        if int(tok) == image_pad_token_id:
            if not in_span:
                start = idx
                in_span = True
        else:
            if in_span:
                spans.append((start, idx))
                in_span = False
    if in_span:
        spans.append((start, len(input_ids)))
    return spans
