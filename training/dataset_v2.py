"""Study 2 (v2) No-Ceiling Compositional Benchmark with Counterbalanced Recomputed Twins.

Eliminates the two bottlenecks identified in Study 1:
  1. No 100%-saturated simple lookup tasks — all 3 tasks require multi-image OCR/feature extraction
     plus non-commutative sequential or cross-document composition:
       - svhn_arith     : Cluttered street-plate digits with distractor corner digits & noise
       - receipt_audit  : Multi-line SROIE/CORD-style receipts with cross-document tax/tip/sub math
       - visual_program : Multi-step visual state machine (START -> ADD/SUB/MUL cards)
  2. Built-in counterbalanced order twins (`orig` + `perm`): permutations are constructed at
     dataset generation time with `expected_answer` and `distractor_answers` recomputed from
     scratch on the permuted sequence (zero post-hoc label corruption).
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
from core.ir import AssetPart, Conversation, TextPart, Turn


def _to_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _draw_text(
    img: Image.Image,
    text: str,
    xy: tuple[int, int],
    *,
    scale: int = 3,
    fg: tuple[int, int, int] = (15, 23, 42),
    bg: tuple[int, int, int] | None = None,
) -> None:
    w = max(12, len(text) * 7 + 6)
    h = 16
    rgba = Image.new("RGBA", (w, h), (*bg, 255) if bg is not None else (0, 0, 0, 0))
    ImageDraw.Draw(rgba).text((3, 2), text, fill=(*fg, 255))
    big = rgba.resize((w * scale, h * scale), Image.Resampling.NEAREST)
    img.paste(big, xy, big)


def _render_svhn_plate(rng: random.Random, value: int, distractor_a: int, distractor_b: int) -> bytes:
    """Cluttered street-number plate (448x448) with gradient bands, speckle noise & corner distractors."""
    base_themes = [
        ((216, 224, 235), (30, 41, 59)),
        ((232, 223, 208), (58, 42, 26)),
        ((206, 226, 218), (20, 52, 43)),
        ((228, 216, 232), (54, 28, 66)),
    ]
    bg, fg = rng.choice(base_themes)
    img = Image.new("RGB", (448, 448), bg)
    draw = ImageDraw.Draw(img)

    # Background horizontal clutter stripes & speckle dots
    for y in range(0, 448, 28):
        band_c = tuple(max(0, min(255, c + rng.randint(-18, 18))) for c in bg)
        draw.rectangle([0, y, 448, y + 14], fill=band_c)
    for _ in range(180):
        x, y = rng.randrange(448), rng.randrange(448)
        dot_c = tuple(max(0, min(255, c + rng.randint(-45, 45))) for c in bg)
        draw.rectangle([x, y, x + 4, y + 4], fill=dot_c)

    # Central bolted street-sign plaque with slight positional jitter
    jx, jy = rng.randint(-18, 18), rng.randint(-18, 18)
    px0, py0, px1, py1 = 56 + jx, 84 + jy, 392 + jx, 364 + jy
    plaque_bg = tuple(max(0, min(255, c + rng.randint(10, 25))) for c in bg)
    draw.rectangle([px0, py0, px1, py1], fill=plaque_bg, outline=fg, width=6)

    # Distractor micro-numbers in corners (like apartment/unit/street prefixes)
    _draw_text(img, f"ST-{distractor_a}", (px0 + 12, py0 + 12), scale=2, fg=(110, 118, 130))
    _draw_text(img, f"#{distractor_b}", (px1 - 76, py1 - 38), scale=2, fg=(110, 118, 130))

    # Main centered 2-digit/1-digit house number
    txt = str(value)
    tx = px0 + (336 - len(txt) * 7 * 9) // 2
    _draw_text(img, txt, (max(px0 + 16, tx), py0 + 86), scale=9, fg=fg)
    return _to_png(img)


def _render_receipt(
    rng: random.Random,
    store_code: str,
    sub: int,
    tax: int,
    tip: int,
) -> bytes:
    """Dense SROIE/CORD-style itemized mini-receipt (448x448)."""
    paper = (250, 248, 242)
    ink = (28, 32, 38)
    img = Image.new("RGB", (448, 448), (222, 226, 232))
    draw = ImageDraw.Draw(img)
    draw.rectangle([36, 20, 412, 428], fill=paper, outline=(160, 166, 176), width=3)

    # Subtle paper crinkle lines
    for _ in range(35):
        y = rng.randint(28, 420)
        draw.line([(42, y), (406, y + rng.randint(-3, 3))], fill=(238, 235, 226), width=1)

    total = sub + tax + tip
    item1 = rng.randint(4, max(5, sub - 4))
    item2 = sub - item1

    _draw_text(img, f"CAFE {store_code}", (64, 36), scale=3, fg=ink)
    draw.line([(56, 86), (392, 86)], fill=ink, width=2)
    _draw_text(img, f"ITEM A      {item1:3d}", (58, 100), scale=2, fg=ink)
    _draw_text(img, f"ITEM B      {item2:3d}", (58, 136), scale=2, fg=ink)
    draw.line([(56, 178), (392, 178)], fill=ink, width=2)
    _draw_text(img, f"SUB    {sub:3d}", (64, 194), scale=3, fg=ink)
    _draw_text(img, f"TAX    {tax:3d}", (64, 246), scale=3, fg=(180, 45, 45))
    _draw_text(img, f"TIP    {tip:3d}", (64, 298), scale=3, fg=(30, 96, 168))
    draw.line([(56, 350), (392, 350)], fill=ink, width=3)
    _draw_text(img, f"TOT    {total:3d}", (64, 364), scale=3, fg=ink)
    return _to_png(img)


def _render_prog_card(kind: str, val: int) -> bytes:
    """Visual state-machine instruction card (`START`, `ADD`, `SUB`, `MUL`)."""
    styles = {
        "START": ((241, 245, 249), (15, 23, 42), "INIT"),
        "ADD": ((236, 253, 245), (5, 122, 85), "ADD +"),
        "SUB": ((254, 242, 242), (185, 28, 28), "SUB -"),
        "MUL": ((239, 246, 255), (29, 78, 216), "MUL x"),
    }
    bg, accent, title = styles[kind]
    img = Image.new("RGB", (448, 448), bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle([18, 18, 430, 430], outline=accent, width=8)
    draw.rectangle([18, 18, 430, 118], fill=accent)
    _draw_text(img, title, (110, 44), scale=4, fg=(255, 255, 255))
    txt = str(val)
    tx = (448 - len(txt) * 7 * 9) // 2
    _draw_text(img, txt, (max(36, tx), 188), scale=9, fg=accent)
    return _to_png(img)


def _eval_lr(values: list[int], ops: list[str]) -> int:
    acc = values[0]
    for op, v in zip(ops, values[1:]):
        if op == "+":
            acc += v
        elif op == "-":
            acc -= v
        else:
            acc *= v
    return acc


def _build_svhn_records(
    rng: random.Random,
    store: AssetStore,
    split: str,
    n: int,
    idx: int,
    *,
    make_twin: bool,
) -> list[dict[str, Any]]:
    vals = [rng.randint(2, 19) for _ in range(n)]
    ops = [rng.choice(["+", "-", "*"]) for _ in range(n - 1)]
    # Ensure at least one non-commutative "-" or "*" so order strictly changes result
    if "-" not in ops and "*" not in ops:
        ops[0] = "-"

    assets: list[tuple[str, int]] = []
    for j, v in enumerate(vals):
        png = _render_svhn_plate(rng, v, rng.randint(10, 99), rng.randint(1, 9))
        meta = store.ingest_image_bytes(
            png,
            filename=f"v2_svhn_{split}_n{n}_{idx}_{j}_{v}.png",
            content_type="image/png",
        )
        assets.append((meta.asset_id, v))

    variants: list[tuple[str, list[tuple[str, int]]]] = [("orig", assets)]
    if make_twin:
        perm_assets = list(reversed(assets))
        if [v for _, v in perm_assets] == [v for _, v in assets]:
            perm_assets = assets[1:] + assets[:1]
        variants.append(("perm", perm_assets))

    group_id = f"{split}_svhn_n{n}_{idx:03d}"
    out: list[dict[str, Any]] = []
    for var_name, seq in variants:
        seq_vals = [v for _, v in seq]
        ans = _eval_lr(seq_vals, ops)
        rev_ans = _eval_lr(list(reversed(seq_vals)), ops)

        parts: list[Any] = [
            TextPart(
                text=(
                    "Read the large center plaque integer on each street plate (ignore tiny corner unit tags). "
                    "Evaluate strictly left-to-right (no PEMDAS). Reply with ONLY the final integer.\n"
                )
            )
        ]
        for j, (aid, _) in enumerate(seq):
            if j > 0:
                op_word = {"+": "plus", "-": "minus", "*": "times"}[ops[j - 1]]
                parts.append(TextPart(text=f" {op_word} "))
            parts.append(AssetPart(asset_id=aid, modality="image", fallback_text=f"plate #{j + 1}", label=f"p{j + 1}"))

        sid = f"{group_id}_{var_name}"
        conv = Conversation(conversation_id=sid, turns=[Turn(turn_id="t1", role="user", parts=parts)])
        out.append(
            {
                "sample_id": sid,
                "twin_group_id": group_id,
                "perm_variant": var_name,
                "split": split,
                "task_type": "svhn_arith",
                "n_images": n,
                "conversation": conv.model_dump(mode="json"),
                "expected_answer": str(ans),
                "distractor_answers": [str(rev_ans)] if rev_ans != ans else [],
            }
        )
    return out


def _build_receipt_records(
    rng: random.Random,
    store: AssetStore,
    split: str,
    n: int,
    idx: int,
    *,
    make_twin: bool,
) -> list[dict[str, Any]]:
    receipts: list[dict[str, Any]] = []
    for j in range(n):
        sub = rng.randint(15, 65)
        tax = rng.randint(2, 14)
        tip = rng.randint(3, 18)
        code = f"{chr(65 + (idx + j) % 26)}{rng.randint(10, 99)}"
        png = _render_receipt(rng, code, sub, tax, tip)
        meta = store.ingest_image_bytes(
            png,
            filename=f"v2_rcpt_{split}_n{n}_{idx}_{j}.png",
            content_type="image/png",
        )
        receipts.append({"asset_id": meta.asset_id, "SUB": sub, "TAX": tax, "TIP": tip, "TOT": sub + tax + tip})

    # Fixed slot query indices (e.g. Receipt a, Receipt b, Receipt c)
    s_a, s_b, s_c = rng.sample(range(n), 3)
    f1, f2, f3 = rng.choice([("TAX", "TIP", "TAX"), ("TIP", "TAX", "SUB"), ("TOT", "SUB", "TIP")])

    variants: list[tuple[str, list[dict[str, Any]]]] = [("orig", receipts)]
    if make_twin:
        shuf = receipts[:]
        shuf.reverse()
        variants.append(("perm", shuf))

    group_id = f"{split}_rcpt_n{n}_{idx:03d}"
    out: list[dict[str, Any]] = []
    for var_name, seq in variants:
        ans = seq[s_a][f1] + seq[s_b][f2] - seq[s_c][f3]
        # Distractor swap answers if the model grabs the right field from the wrong receipt
        distractors = set()
        for k in range(n):
            if k != s_a:
                d = seq[k][f1] + seq[s_b][f2] - seq[s_c][f3]
                if d != ans:
                    distractors.add(str(d))
            if k != s_c:
                d = seq[s_a][f1] + seq[s_b][f2] - seq[k][f3]
                if d != ans:
                    distractors.add(str(d))

        parts: list[Any] = [
            TextPart(text="Audit these receipts carefully. Reply with ONLY the final integer.\n")
        ]
        for j, r in enumerate(seq):
            parts.append(TextPart(text=f"Receipt {j + 1}: "))
            parts.append(AssetPart(asset_id=r["asset_id"], modality="image", fallback_text=f"receipt {j + 1}", label=f"r{j + 1}"))
            parts.append(TextPart(text="  "))

        parts.append(
            TextPart(
                text=(
                    f"\nQuestion: Compute ({f1} on Receipt {s_a + 1}) + "
                    f"({f2} on Receipt {s_b + 1}) - ({f3} on Receipt {s_c + 1})."
                )
            )
        )
        sid = f"{group_id}_{var_name}"
        conv = Conversation(conversation_id=sid, turns=[Turn(turn_id="t1", role="user", parts=parts)])
        out.append(
            {
                "sample_id": sid,
                "twin_group_id": group_id,
                "perm_variant": var_name,
                "split": split,
                "task_type": "receipt_audit",
                "n_images": n,
                "conversation": conv.model_dump(mode="json"),
                "expected_answer": str(ans),
                "distractor_answers": sorted(distractors)[:8],
            }
        )
    return out


def _exec_prog(init_val: int, steps: list[tuple[str, int, str]]) -> int:
    v = init_val
    for kind, num, _ in steps:
        if kind == "ADD":
            v += num
        elif kind == "SUB":
            v -= num
        else:
            v *= num
    return v


def _build_visual_program_records(
    rng: random.Random,
    store: AssetStore,
    split: str,
    n: int,
    idx: int,
    *,
    make_twin: bool,
) -> list[dict[str, Any]]:
    init_val = rng.randint(3, 15)
    start_meta = store.ingest_image_bytes(
        _render_prog_card("START", init_val),
        filename=f"v2_prog_{split}_n{n}_{idx}_start.png",
        content_type="image/png",
    )

    steps: list[tuple[str, int, str]] = []
    kinds = ["ADD", "SUB", "MUL"]
    for j in range(n - 1):
        k = kinds[(idx + j) % 3] if j < 2 else rng.choice(kinds)
        operand = rng.randint(2, 6) if k == "MUL" else rng.randint(2, 14)
        meta = store.ingest_image_bytes(
            _render_prog_card(k, operand),
            filename=f"v2_prog_{split}_n{n}_{idx}_s{j}_{k}_{operand}.png",
            content_type="image/png",
        )
        steps.append((k, operand, meta.asset_id))

    variants: list[tuple[str, list[tuple[str, int, str]]]] = [("orig", steps)]
    if make_twin:
        rev_steps = list(reversed(steps))
        variants.append(("perm", rev_steps))

    group_id = f"{split}_prog_n{n}_{idx:03d}"
    out: list[dict[str, Any]] = []
    for var_name, step_seq in variants:
        ans = _exec_prog(init_val, step_seq)
        rev_ans = _exec_prog(init_val, list(reversed(step_seq)))

        parts: list[Any] = [
            TextPart(
                text=(
                    "Execute this visual program strictly in step order from the initial state. "
                    "Reply with ONLY the final integer.\nInitial state: "
                )
            ),
            AssetPart(asset_id=start_meta.asset_id, modality="image", fallback_text="initial card", label="init"),
            TextPart(text=" "),
        ]
        for j, (_, _, aid) in enumerate(step_seq):
            parts.append(TextPart(text=f"-> Step {j + 1}: "))
            parts.append(AssetPart(asset_id=aid, modality="image", fallback_text=f"step {j + 1} card", label=f"s{j + 1}"))
            parts.append(TextPart(text=" "))

        sid = f"{group_id}_{var_name}"
        conv = Conversation(conversation_id=sid, turns=[Turn(turn_id="t1", role="user", parts=parts)])
        out.append(
            {
                "sample_id": sid,
                "twin_group_id": group_id,
                "perm_variant": var_name,
                "split": split,
                "task_type": "visual_program",
                "n_images": n,
                "conversation": conv.model_dump(mode="json"),
                "expected_answer": str(ans),
                "distractor_answers": [str(rev_ans)] if rev_ans != ans else [],
            }
        )
    return out


V2_BUILDERS = {
    "svhn_arith": _build_svhn_records,
    "receipt_audit": _build_receipt_records,
    "visual_program": _build_visual_program_records,
}


def generate_v2_curriculum(
    out_dir: Path,
    *,
    train_per_bucket: int = 30,
    eval_base_per_bucket: int = 10,
    train_counts: list[int] = [3, 4, 5],
    eval_counts: list[int] = [3, 5, 7, 9],
    seed: int = 100,
    data_dir: Path = Path("data"),
) -> tuple[Path, Path]:
    """Generate Study 2 train split and counterbalanced-twin eval split."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    store = AssetStore(data_dir)

    train_path = out_dir / "train.jsonl"
    with train_path.open("w", encoding="utf-8") as fh:
        for tname, builder in V2_BUILDERS.items():
            for n in train_counts:
                for idx in range(train_per_bucket):
                    for rec in builder(rng, store, "train", n, idx, make_twin=False):
                        fh.write(json.dumps(rec) + "\n")

    eval_path = out_dir / "eval.jsonl"
    with eval_path.open("w", encoding="utf-8") as fh:
        for tname, builder in V2_BUILDERS.items():
            for n in eval_counts:
                for idx in range(eval_base_per_bucket):
                    # Emit both orig + order-reversed twin with freshly recomputed ground truth!
                    for rec in builder(rng, store, "eval", n, idx, make_twin=True):
                        fh.write(json.dumps(rec) + "\n")

    return train_path, eval_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Study 2 (v2) no-ceiling curriculum.")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/datasets/v2_no_ceiling"))
    parser.add_argument("--train-per-bucket", type=int, default=30)
    parser.add_argument("--eval-base-per-bucket", type=int, default=10)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    tp, ep = generate_v2_curriculum(
        args.out,
        train_per_bucket=args.train_per_bucket,
        eval_base_per_bucket=args.eval_base_per_bucket,
        seed=args.seed,
        data_dir=args.data_dir,
    )
    t_cnt = sum(1 for ln in tp.read_text(encoding="utf-8").splitlines() if ln.strip())
    e_cnt = sum(1 for ln in ep.read_text(encoding="utf-8").splitlines() if ln.strip())
    print(f"Generated Study 2 dataset: train={t_cnt} ({tp}), eval={e_cnt} ({ep})")


if __name__ == "__main__":
    main()
