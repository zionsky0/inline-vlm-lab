"""Multi-task 448x448 multimodal binding curriculum generator & Qwen2.5-VL message builder.

Generates 4 complementary tasks sharing pinned 448x448 tiles (256 visual tokens/image on Qwen2.5-VL):
  1. arith_chain       — Non-commutative left-to-right arithmetic (strict order sensitivity)
  2. attr_swap         — Near-duplicate visual cards with distractor codes (measures attribute-swap rate)
  3. key_value_lookup  — Multi-hop visual key -> matching card -> secret token lookup
  4. visual_diff       — 4x4 colored grid cell-difference counting between referenced tiles
"""

from __future__ import annotations

import argparse
import io
import json
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from core.assets import AssetStore
from core.compiler import compile_conversation
from core.ir import (
    AssetPart,
    CompileConfig,
    CompiledAssetPart,
    CompiledTextPart,
    CompiledTurn,
    Conversation,
    TextPart,
    Turn,
)

PALETTE: list[tuple[str, tuple[int, int, int]]] = [
    ("red", (220, 68, 68)),
    ("blue", (59, 130, 246)),
    ("green", (34, 197, 94)),
    ("amber", (245, 158, 11)),
    ("purple", (168, 85, 247)),
    ("teal", (20, 184, 166)),
    ("pink", (236, 72, 153)),
    ("slate", (100, 116, 139)),
]
SHAPES = ["circle", "square", "triangle", "diamond"]


def _to_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _draw_scaled_text(img: Image.Image, text: str, xy: tuple[int, int], scale: int = 4, fg=(15, 23, 42), bg=(248, 250, 252)) -> None:
    w = max(16, len(text) * 8 + 8)
    h = 20
    small = Image.new("RGB", (w, h), bg)
    ImageDraw.Draw(small).text((4, 4), text, fill=fg)
    big = small.resize((w * scale, h * scale), Image.Resampling.NEAREST)
    img.paste(big, xy)


def _draw_shape(draw: ImageDraw.ImageDraw, shape: str, box: tuple[int, int, int, int], fill: tuple[int, int, int]) -> None:
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    if shape == "circle":
        draw.ellipse([x0, y0, x1, y1], fill=fill, outline=(15, 23, 42), width=5)
    elif shape == "square":
        draw.rectangle([x0, y0, x1, y1], fill=fill, outline=(15, 23, 42), width=5)
    elif shape == "triangle":
        draw.polygon([(cx, y0), (x1, y1), (x0, y1)], fill=fill, outline=(15, 23, 42))
    else:
        draw.polygon([(cx, y0), (x1, cy), (cx, y1), (x0, cy)], fill=fill, outline=(15, 23, 42))


def _render_digit_tile(digit: int, bg_rgb: tuple[int, int, int], border_rgb: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (448, 448), bg_rgb)
    draw = ImageDraw.Draw(img)
    draw.rectangle([16, 16, 432, 432], outline=border_rgb, width=8)
    _draw_scaled_text(img, str(digit), (144, 124), scale=10, fg=(15, 23, 42), bg=bg_rgb)
    return _to_png(img)


def _render_attr_card(shape: str, rgb: tuple[int, int, int], code: str, badge: str) -> bytes:
    bg = (248, 250, 252)
    img = Image.new("RGB", (448, 448), bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle([16, 16, 432, 432], outline=(30, 41, 59), width=6)
    _draw_shape(draw, shape, (124, 56, 324, 256), rgb)
    draw.rectangle([48, 296, 400, 404], fill=(15, 23, 42))
    _draw_scaled_text(img, f"{badge}:{code}", (64, 316), scale=4, fg=(255, 255, 255), bg=(15, 23, 42))
    return _to_png(img)


def _render_key_card(shape: str, rgb: tuple[int, int, int]) -> bytes:
    bg = (241, 245, 249)
    img = Image.new("RGB", (448, 448), bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle([16, 16, 432, 432], outline=(15, 23, 42), width=8)
    _draw_scaled_text(img, "KEY", (148, 40), scale=5, fg=(15, 23, 42), bg=bg)
    _draw_shape(draw, shape, (124, 148, 324, 348), rgb)
    return _to_png(img)


def _render_grid_tile(grid: list[list[int]], color_rgb: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (448, 448), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([16, 16, 432, 432], outline=(15, 23, 42), width=6)
    cell = 96
    origin = 32
    for r in range(4):
        for c in range(4):
            x0, y0 = origin + c * cell, origin + r * cell
            fill = color_rgb if grid[r][c] else (241, 245, 249)
            draw.rectangle([x0 + 4, y0 + 4, x0 + cell - 4, y0 + cell - 4], fill=fill, outline=(30, 41, 59), width=3)
    return _to_png(img)


def _make_arith_sample(rng: random.Random, store: AssetStore, split: str, n: int, idx: int) -> dict[str, Any]:
    bgs = [(248, 250, 252), (241, 245, 249), (239, 246, 255), (240, 253, 244)]
    borders = [(30, 41, 59), (59, 130, 246), (16, 185, 129), (234, 88, 12)]
    ops = ["+", "-", "*"]
    digits = [rng.randint(1, 9) for _ in range(n)]
    chosen_ops = [rng.choice(ops) for _ in range(n - 1)]

    val = digits[0]
    for op, d in zip(chosen_ops, digits[1:]):
        val = val + d if op == "+" else (val - d if op == "-" else val * d)

    # Also compute reversed-order value as a distractor for swap detection
    rev_val = digits[-1]
    for op, d in zip(chosen_ops, reversed(digits[:-1])):
        rev_val = rev_val + d if op == "+" else (rev_val - d if op == "-" else rev_val * d)

    parts: list[Any] = [
        TextPart(text="Evaluate strictly left-to-right (no PEMDAS). Reply with ONLY the final integer.\n")
    ]
    for j, d in enumerate(digits):
        meta = store.ingest_image_bytes(
            _render_digit_tile(d, bgs[(idx + j) % len(bgs)], borders[(idx + j) % len(borders)]),
            filename=f"arith_{split}_n{n}_{idx}_{j}_{d}.png",
            content_type="image/png",
        )
        if j > 0:
            op_word = {"+": "plus", "-": "minus", "*": "times"}[chosen_ops[j - 1]]
            parts.append(TextPart(text=f" {op_word} "))
        parts.append(AssetPart(asset_id=meta.asset_id, modality="image", fallback_text=f"image #{j + 1}", label=f"d{d}"))

    conv = Conversation(
        conversation_id=f"{split}_arith_n{n}_{idx:03d}",
        turns=[Turn(turn_id="t1", role="user", parts=parts)],
    )
    distractors = [str(rev_val)] if rev_val != val else []
    return {
        "sample_id": conv.conversation_id,
        "split": split,
        "task_type": "arith_chain",
        "n_images": n,
        "conversation": conv.model_dump(mode="json"),
        "expected_answer": str(val),
        "distractor_answers": distractors,
    }


def _make_attr_swap_sample(rng: random.Random, store: AssetStore, split: str, n: int, idx: int) -> dict[str, Any]:
    """Near-duplicate cards sharing similar visual structure; asks for code of a specific referenced slot."""
    used_codes: set[str] = set()
    cards: list[dict[str, Any]] = []
    parts: list[Any] = [
        TextPart(text="Inspect each item card carefully. Reply with ONLY the 4-digit code.\n")
    ]
    # Pick distinct (shape, color) combinations where possible
    combos = [(s, c_name, rgb) for s in SHAPES for (c_name, rgb) in PALETTE]
    rng.shuffle(combos)

    for j in range(n):
        shape, color_name, rgb = combos[j % len(combos)]
        code = str(rng.randint(1000, 9999))
        while code in used_codes:
            code = str(rng.randint(1000, 9999))
        used_codes.add(code)
        meta = store.ingest_image_bytes(
            _render_attr_card(shape, rgb, code, f"C{j + 1}"),
            filename=f"swap_{split}_n{n}_{idx}_{j}_{code}.png",
            content_type="image/png",
        )
        cards.append({"asset_id": meta.asset_id, "code": code, "shape": shape, "color": color_name})
        parts.append(TextPart(text=f"Item {j + 1} is "))
        parts.append(AssetPart(asset_id=meta.asset_id, modality="image", fallback_text=f"item {j + 1}", label=f"item_{j + 1}"))
        parts.append(TextPart(text=". "))

    target_idx = rng.randrange(n)
    target = cards[target_idx]
    parts.append(TextPart(text=f"\nQuestion: What is the 4-digit code shown on Item {target_idx + 1}?"))
    distractors = [c["code"] for i, c in enumerate(cards) if i != target_idx]

    conv = Conversation(
        conversation_id=f"{split}_swap_n{n}_{idx:03d}",
        turns=[Turn(turn_id="t1", role="user", parts=parts)],
    )
    return {
        "sample_id": conv.conversation_id,
        "split": split,
        "task_type": "attr_swap",
        "n_images": n,
        "target_slot": target_idx,
        "conversation": conv.model_dump(mode="json"),
        "expected_answer": target["code"],
        "distractor_answers": distractors,
    }


def _make_kv_lookup_sample(rng: random.Random, store: AssetStore, split: str, n: int, idx: int) -> dict[str, Any]:
    """Multi-hop visual lookup: first image is a KEY shape+color; find matching card among remaining N-1."""
    n = max(3, n)
    combos = [(s, c_name, rgb) for s in SHAPES for (c_name, rgb) in PALETTE]
    rng.shuffle(combos)
    chosen = combos[: n - 1]
    target_k = rng.randrange(len(chosen))
    key_shape, _, key_rgb = chosen[target_k]

    key_meta = store.ingest_image_bytes(
        _render_key_card(key_shape, key_rgb),
        filename=f"kv_{split}_n{n}_{idx}_key.png",
        content_type="image/png",
    )

    parts: list[Any] = [
        TextPart(text="Find the vault card whose colored shape matches the KEY card. Reply with ONLY the 4-digit code.\nKEY card: "),
        AssetPart(asset_id=key_meta.asset_id, modality="image", fallback_text="the key card", label="key"),
        TextPart(text="\nVault cards: "),
    ]

    codes: list[str] = []
    used: set[str] = set()
    for j, (shape, _, rgb) in enumerate(chosen):
        code = str(rng.randint(1000, 9999))
        while code in used:
            code = str(rng.randint(1000, 9999))
        used.add(code)
        codes.append(code)
        meta = store.ingest_image_bytes(
            _render_attr_card(shape, rgb, code, "ID"),
            filename=f"kv_{split}_n{n}_{idx}_v{j}_{code}.png",
            content_type="image/png",
        )
        parts.append(TextPart(text=f"Vault {j + 1} "))
        parts.append(AssetPart(asset_id=meta.asset_id, modality="image", fallback_text=f"vault {j + 1}", label=f"v{j + 1}"))
        parts.append(TextPart(text="; "))

    expected = codes[target_k]
    distractors = [c for i, c in enumerate(codes) if i != target_k]

    conv = Conversation(
        conversation_id=f"{split}_kv_n{n}_{idx:03d}",
        turns=[Turn(turn_id="t1", role="user", parts=parts)],
    )
    return {
        "sample_id": conv.conversation_id,
        "split": split,
        "task_type": "key_value_lookup",
        "n_images": n,
        "target_slot": target_k + 1,
        "conversation": conv.model_dump(mode="json"),
        "expected_answer": expected,
        "distractor_answers": distractors,
    }


def _make_visual_diff_sample(rng: random.Random, store: AssetStore, split: str, n: int, idx: int) -> dict[str, Any]:
    """Compare two specified 4x4 grids among N similar grids and count differing cells."""
    base_grid = [[rng.randint(0, 1) for _ in range(4)] for _ in range(4)]
    _, rgb = PALETTE[idx % len(PALETTE)]
    grids: list[list[list[int]]] = []

    for j in range(n):
        g = [row[:] for row in base_grid]
        flips = rng.randint(1, 4) if j > 0 else 0
        positions = [(r, c) for r in range(4) for c in range(4)]
        rng.shuffle(positions)
        for r, c in positions[:flips]:
            g[r][c] ^= 1
        grids.append(g)

    pair_a, pair_b = rng.sample(range(n), 2)
    diff_count = sum(
        1 for r in range(4) for c in range(4) if grids[pair_a][r][c] != grids[pair_b][r][c]
    )

    parts: list[Any] = [
        TextPart(text="Each grid is 4x4 colored/blank cells. Reply with ONLY an integer count.\n")
    ]
    for j, g in enumerate(grids):
        meta = store.ingest_image_bytes(
            _render_grid_tile(g, rgb),
            filename=f"diff_{split}_n{n}_{idx}_g{j}.png",
            content_type="image/png",
        )
        parts.append(TextPart(text=f"Grid {j + 1}: "))
        parts.append(AssetPart(asset_id=meta.asset_id, modality="image", fallback_text=f"grid {j + 1}", label=f"g{j + 1}"))
        parts.append(TextPart(text=" "))

    parts.append(
        TextPart(
            text=f"\nQuestion: How many cells differ between Grid {pair_a + 1} and Grid {pair_b + 1}?"
        )
    )
    conv = Conversation(
        conversation_id=f"{split}_diff_n{n}_{idx:03d}",
        turns=[Turn(turn_id="t1", role="user", parts=parts)],
    )
    return {
        "sample_id": conv.conversation_id,
        "split": split,
        "task_type": "visual_diff",
        "n_images": n,
        "conversation": conv.model_dump(mode="json"),
        "expected_answer": str(diff_count),
        "distractor_answers": [],
    }


TASK_GENERATORS = {
    "arith_chain": _make_arith_sample,
    "attr_swap": _make_attr_swap_sample,
    "key_value_lookup": _make_kv_lookup_sample,
    "visual_diff": _make_visual_diff_sample,
}


def generate_curriculum(
    out_dir: Path,
    *,
    train_samples_per_n: int = 30,
    eval_samples_per_n: int = 10,
    train_counts: list[int] = [2, 4, 6],
    eval_counts: list[int] = [2, 4, 6, 8, 10],
    tasks: list[str] | None = None,
    seed: int = 42,
    data_dir: Path = Path("data"),
) -> tuple[Path, Path]:
    """Generate multi-task train and OOD scaling-cliff eval JSONL splits."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    asset_store = AssetStore(data_dir)
    selected_tasks = tasks or list(TASK_GENERATORS.keys())

    def _write_split(split_name: str, counts: list[int], per_n: int) -> Path:
        path = out_dir / f"{split_name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for task_name in selected_tasks:
                gen_fn = TASK_GENERATORS[task_name]
                for n in counts:
                    if task_name == "key_value_lookup" and n < 3:
                        continue
                    for idx in range(per_n):
                        row = gen_fn(rng, asset_store, split_name, n, idx)
                        fh.write(json.dumps(row) + "\n")
        return path

    train_path = _write_split("train", train_counts, train_samples_per_n)
    eval_path = _write_split("eval", eval_counts, eval_samples_per_n)
    return train_path, eval_path


def compiled_turns_to_qwen_messages(
    compiled_turns: list[CompiledTurn],
    asset_store: AssetStore,
    rendition_profile: str,
    *,
    assistant_answer: str | None = None,
) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    """Convert `CompiledTurn[]` into Qwen2.5-VL chat messages + ordered PIL images."""
    messages: list[dict[str, Any]] = []
    images: list[Image.Image] = []

    for turn in compiled_turns:
        content: list[dict[str, Any]] = []
        for part in turn.parts:
            if isinstance(part, CompiledTextPart):
                content.append({"type": "text", "text": part.text})
            elif isinstance(part, CompiledAssetPart):
                img_bytes = asset_store.read_rendition_bytes(part.asset_id, rendition_profile)
                pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                images.append(pil_img)
                content.append({"type": "image", "image": pil_img})
        messages.append({"role": turn.role, "content": content})

    if assistant_answer is not None:
        messages.append(
            {"role": "assistant", "content": [{"type": "text", "text": assistant_answer}]}
        )

    return messages, images


def load_compiled_samples(
    jsonl_path: Path,
    *,
    layout: str,
    indexing: str,
    rendition_profile: str,
    permutation_seed: int | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load JSONL rows and compile each Conversation with the exact CompileConfig."""
    lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if limit is not None:
        lines = lines[:limit]

    out: list[dict[str, Any]] = []
    for i, line in enumerate(lines):
        row = json.loads(line)
        conv = Conversation.model_validate(row["conversation"])
        cfg = CompileConfig(
            layout=layout,  # type: ignore[arg-type]
            indexing=indexing,  # type: ignore[arg-type]
            rendition_profile=rendition_profile,
            permutation_seed=(permutation_seed + i) if permutation_seed is not None else None,
        )
        compiled = compile_conversation(conv, cfg)
        out.append(
            {
                "sample_id": row["sample_id"],
                "task_type": row.get("task_type", "unknown"),
                "n_images": row.get("n_images", 0),
                "target_slot": row.get("target_slot"),
                "twin_group_id": row.get("twin_group_id"),
                "muir_idx": row.get("muir_idx"),
                "counterpart_idx": row.get("counterpart_idx"),
                "expected_answer": str(row["expected_answer"]).strip(),
                "target_text": str(row.get("target_text", row["expected_answer"])).strip(),
                "ground_truth_operands": row.get("ground_truth_operands"),
                "prompt_topology": row.get("prompt_topology"),
                "distractor_answers": [str(x) for x in row.get("distractor_answers", [])],
                "compiled_turns": compiled,
                "ir_hash": conv.ir_hash(),
                "compile_config": cfg.model_dump(mode="json"),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate multi-task T4 training + OOD eval curriculum.")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/datasets/t4_massive"))
    parser.add_argument("--train-per-n", type=int, default=30)
    parser.add_argument("--eval-per-n", type=int, default=10)
    parser.add_argument("--train-counts", type=int, nargs="+", default=[2, 4, 6])
    parser.add_argument("--eval-counts", type=int, nargs="+", default=[2, 4, 6, 8, 10])
    parser.add_argument("--tasks", nargs="+", default=list(TASK_GENERATORS.keys()))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    train_p, eval_p = generate_curriculum(
        args.out,
        train_samples_per_n=args.train_per_n,
        eval_samples_per_n=args.eval_per_n,
        train_counts=args.train_counts,
        eval_counts=args.eval_counts,
        tasks=args.tasks,
        seed=args.seed,
        data_dir=args.data_dir,
    )
    print(f"Generated train={train_p} and eval={eval_p}")


if __name__ == "__main__":
    main()
