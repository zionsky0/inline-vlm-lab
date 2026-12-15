"""Generate chained-arithmetic binding-cliff benchmarks (N = 2, 4, 6, 8) or ingest a Kaggle image folder."""

from __future__ import annotations

import argparse
import io
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

from core.assets import AssetStore
from core.ir import AssetPart, Conversation, TextPart, Turn


def _render_digit_tile(digit: int, bg_rgb: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (256, 256), bg_rgb)
    draw = ImageDraw.Draw(img)
    draw.rectangle([12, 12, 244, 244], outline=(15, 23, 42), width=4)
    # Draw large crisp digit in center using scaled bitmap text
    txt = str(digit)
    small = Image.new("RGB", (32, 32), bg_rgb)
    sdraw = ImageDraw.Draw(small)
    sdraw.text((12, 10), txt, fill=(15, 23, 42))
    big = small.resize((192, 192), Image.Resampling.NEAREST)
    img.paste(big, (32, 32))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def generate_arithmetic_cliff(
    out_dir: Path,
    *,
    counts: list[int] = [2, 4, 6],
    samples_per_n: int = 4,
    seed: int = 123,
    data_dir: Path = Path("data"),
) -> Path:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    asset_store = AssetStore(data_dir)
    dataset_path = out_dir / "dataset.jsonl"

    bgs = [(248, 250, 252), (241, 245, 249), (239, 246, 255), (240, 253, 244)]
    ops = ["+", "-", "*"]

    with dataset_path.open("w", encoding="utf-8") as fh:
        for n in counts:
            for idx in range(samples_per_n):
                digits = [rng.randint(1, 9) for _ in range(n)]
                chosen_ops = [rng.choice(ops) for _ in range(n - 1)]

                # Evaluate left-to-right non-commutatively so order strictly matters
                val = digits[0]
                for op, d in zip(chosen_ops, digits[1:]):
                    if op == "+":
                        val += d
                    elif op == "-":
                        val -= d
                    else:
                        val *= d

                parts = [
                    TextPart(
                        text=(
                            "Evaluate left-to-right (no PEMDAS, strictly in the order shown). "
                            "Reply with ONLY the final integer.\n"
                        )
                    )
                ]
                for j, d in enumerate(digits):
                    png = _render_digit_tile(d, bgs[(idx + j) % len(bgs)])
                    meta = asset_store.ingest_image_bytes(
                        png,
                        filename=f"n{n}_s{idx}_d{j}_{d}.png",
                        content_type="image/png",
                    )
                    if j > 0:
                        op_word = {"+": "plus", "-": "minus", "*": "times"}[chosen_ops[j - 1]]
                        parts.append(TextPart(text=f" {op_word} "))
                    parts.append(
                        AssetPart(
                            asset_id=meta.asset_id,
                            modality="image",
                            fallback_text=f"image #{j + 1}",
                            label=f"digit_{d}",
                        )
                    )

                conv = Conversation(
                    conversation_id=f"arith_n{n}_{idx:02d}",
                    turns=[Turn(turn_id="t1", role="user", parts=parts)],
                )
                row = {
                    "sample_id": conv.conversation_id,
                    "n_images": n,
                    "conversation": conv.model_dump(mode="json"),
                    "expected_answer": str(val),
                }
                fh.write(json.dumps(row) + "\n")

    return dataset_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate chained-arithmetic binding-cliff benchmark.")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/datasets/arith_cliff"))
    parser.add_argument("--counts", type=int, nargs="+", default=[2, 4, 6])
    parser.add_argument("--samples-per-n", type=int, default=4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    path = generate_arithmetic_cliff(
        args.out,
        counts=args.counts,
        samples_per_n=args.samples_per_n,
        seed=args.seed,
        data_dir=args.data_dir,
    )
    print(f"Wrote binding-cliff dataset to {path}")


if __name__ == "__main__":
    main()
