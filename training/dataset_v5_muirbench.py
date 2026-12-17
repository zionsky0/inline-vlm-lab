"""Study 5 (v5_muirbench) Real-World Natural-Image Multi-Image Benchmark Builder.

Ingests a balanced, stratified 12-task real-world multi-image evaluation slice from
`MUIRBENCH/MUIRBENCH` (Wang et al., 2024) into `inline-vlm-lab`'s canonical `Conversation` IR:
  - Preserves `MUIRBENCH` counterbalanced counterpart pairs (`idx` <-> `counterpart_idx`) where both
    have `2 <= n_images <= max_images`.
  - Deterministically classifies every human-authored prompt's exact structural topology:
      * `inline_interleaved`: at least one interior text segment strictly between consecutive `<image>`
        placeholders contains lexical tokens (e.g. inline visual options `(B) <image>`, dialogues,
        mid-sentence comparisons).
      * `contiguous_gallery`: all `<image>` placeholders form a single contiguous visual block with
        no lexical words separating consecutive images (natural real-world negative control).
"""

from __future__ import annotations

import argparse
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from core.assets import AssetStore
from core.ir import AssetPart, Conversation, TextPart, Turn


def classify_muir_topology(raw_question_and_options: str) -> str:
    """Exact topological test: do alphanumeric tokens sit strictly between consecutive `<image>` tags?"""
    segments = raw_question_and_options.split("<image>")
    if len(segments) <= 2:
        return "contiguous_gallery"
    interior = segments[1:-1]
    has_intervening_words = any(any(ch.isalnum() for ch in seg) for seg in interior)
    return "inline_interleaved" if has_intervening_words else "contiguous_gallery"


def build_muir_conversation(
    *,
    sample_id: str,
    question: str,
    options: list[str],
    asset_ids: list[str],
) -> tuple[Conversation, str]:
    """Convert a MUIRBENCH item with `<image>` markers into a layout-agnostic `Conversation` IR."""
    option_lines = [f"({chr(65 + i)}) {opt}" for i, opt in enumerate(options)]
    core_prompt = f"Question: {question.strip()}\nOptions:\n" + "\n".join(option_lines)
    topology = classify_muir_topology(core_prompt)

    full_template = (
        "Answer the following multiple-choice question. "
        "Respond directly with ONLY 'Answer: <letter>' (for example, 'Answer: A'). "
        "Do not include any explanation.\n\n"
        + core_prompt
    )
    segments = full_template.split("<image>")
    if len(segments) - 1 != len(asset_ids):
        raise ValueError(
            f"{sample_id}: <image> placeholder count ({len(segments) - 1}) != asset count ({len(asset_ids)})."
        )

    parts: list[Any] = []
    for idx, seg in enumerate(segments):
        if seg:
            parts.append(TextPart(text=seg))
        if idx < len(asset_ids):
            parts.append(
                AssetPart(
                    asset_id=asset_ids[idx],
                    modality="image",
                    fallback_text=f"image #{idx + 1}",
                    label=f"{sample_id}_img{idx + 1}",
                )
            )

    conv = Conversation(
        conversation_id=sample_id,
        turns=[Turn(turn_id="t1", role="user", parts=parts)],
    )
    return conv, topology


def _pil_to_jpeg_bytes(img: Image.Image, max_side: int = 768) -> bytes:
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        rgb = rgb.resize((max(16, int(w * scale)), max(16, int(h * scale))), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def generate_muirbench_slice(
    out_dir: Path,
    *,
    per_task: int = 20,
    max_images: int = 8,
    seed: int = 42,
    data_dir: Path = Path("data"),
) -> Path:
    """Download/ingest stratified 12-task real-world MUIRBENCH slice (`12 * per_task` items)."""
    from datasets import load_dataset

    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    store = AssetStore(data_dir)

    ds = load_dataset("MUIRBENCH/MUIRBENCH", split="test")
    by_idx: dict[str, int] = {str(ds[i]["idx"]): i for i in range(len(ds))}
    by_task: dict[str, list[int]] = defaultdict(list)
    for i in range(len(ds)):
        n_im = len(ds[i]["image_list"])
        if 2 <= n_im <= max_images:
            by_task[str(ds[i]["task"])].append(i)

    selected_indices: list[int] = []
    for task_name in sorted(by_task.keys()):
        pool = by_task[task_name][:]
        rng.shuffle(pool)
        picked: list[int] = []
        used: set[int] = set()
        # Prefer complete counterbalanced pairs first
        for i in pool:
            if len(picked) >= per_task:
                break
            if i in used:
                continue
            c_key = str(ds[i].get("counterpart_idx", ""))
            j = by_idx.get(c_key)
            if (
                j is not None
                and j != i
                and j not in used
                and str(ds[j]["task"]) == task_name
                and 2 <= len(ds[j]["image_list"]) <= max_images
                and len(picked) + 2 <= per_task
            ):
                picked.extend([i, j])
                used.update([i, j])
        # Top up remaining slots if needed
        for i in pool:
            if len(picked) >= per_task:
                break
            if i not in used:
                picked.append(i)
                used.add(i)
        selected_indices.extend(picked)

    eval_path = out_dir / "eval.jsonl"
    topo_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()

    with eval_path.open("w", encoding="utf-8") as fh:
        for row_i in selected_indices:
            row = ds[row_i]
            muir_idx = str(row["idx"])
            sid = f"muir_{int(muir_idx):04d}" if muir_idx.isdigit() else f"muir_{muir_idx}"
            imgs = row["image_list"]
            asset_ids: list[str] = []
            for k, pil_im in enumerate(imgs):
                jpg = _pil_to_jpeg_bytes(pil_im)
                meta = store.ingest_image_bytes(
                    jpg,
                    filename=f"{sid}_img{k + 1}.jpg",
                    content_type="image/jpeg",
                )
                asset_ids.append(meta.asset_id)

            options = [str(o) for o in row["options"]]
            ans = str(row["answer"]).strip().upper()
            conv, topology = build_muir_conversation(
                sample_id=sid,
                question=str(row["question"]),
                options=options,
                asset_ids=asset_ids,
            )
            all_letters = [chr(65 + k) for k in range(len(options))]
            distractors = [lt for lt in all_letters if lt != ans]

            rec = {
                "sample_id": sid,
                "muir_idx": muir_idx,
                "counterpart_idx": str(row.get("counterpart_idx", "")),
                "split": "test",
                "task_type": str(row["task"]),
                "image_relation": str(row.get("image_relation", "")),
                "image_type": str(row.get("image_type", "")),
                "prompt_topology": topology,
                "n_images": len(asset_ids),
                "conversation": conv.model_dump(mode="json"),
                "expected_answer": ans,
                "distractor_answers": distractors,
            }
            fh.write(json.dumps(rec) + "\n")
            topo_counts[topology] += 1
            task_counts[str(row["task"])] += 1

    meta_summary = {
        "total_samples": len(selected_indices),
        "per_task": dict(sorted(task_counts.items())),
        "by_topology": dict(topo_counts),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta_summary, indent=2) + "\n", encoding="utf-8")
    print(f"[MUIRBENCH SLICE READY] {eval_path}: {json.dumps(meta_summary)}", flush=True)
    return eval_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build stratified real-world MUIRBENCH IR dataset.")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/datasets/v5_muirbench"))
    parser.add_argument("--per-task", type=int, default=20)
    parser.add_argument("--max-images", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    generate_muirbench_slice(
        args.out,
        per_task=args.per_task,
        max_images=args.max_images,
        seed=args.seed,
        data_dir=args.data_dir,
    )


if __name__ == "__main__":
    main()
