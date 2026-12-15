"""Generate a synthetic multi-image binding benchmark for zero-Colab validation."""

from __future__ import annotations

import argparse
import io
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

from core.assets import AssetStore
from core.ir import AssetPart, Conversation, TextPart, Turn

PALETTE = [
    ("red", (220, 68, 68)),
    ("blue", (59, 130, 246)),
    ("green", (34, 197, 94)),
    ("amber", (245, 158, 11)),
    ("purple", (168, 85, 247)),
    ("teal", (20, 184, 166)),
]


def _render_card(code: str, color_name: str, rgb: tuple[int, int, int], shape: str) -> bytes:
    img = Image.new("RGB", (512, 512), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([24, 24, 488, 488], outline=(30, 41, 59), width=6)

    if shape == "circle":
        draw.ellipse([136, 96, 376, 336], fill=rgb, outline=(15, 23, 42), width=5)
    elif shape == "square":
        draw.rectangle([136, 96, 376, 336], fill=rgb, outline=(15, 23, 42), width=5)
    else:
        draw.polygon([(256, 96), (384, 336), (128, 336)], fill=rgb, outline=(15, 23, 42))

    # Draw simple crisp label banner (works with default PIL bitmap font)
    draw.rectangle([96, 372, 416, 444], fill=(15, 23, 42))
    draw.text((130, 398), f"CODE:{code}  {color_name.upper()} {shape.upper()}", fill=(255, 255, 255))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def generate_dataset(
    out_dir: Path,
    *,
    samples: int = 12,
    images_per_sample: int = 4,
    seed: int = 42,
    data_dir: Path = Path("data"),
) -> Path:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    asset_store = AssetStore(data_dir)
    shapes = ["circle", "square", "triangle"]
    dataset_path = out_dir / "dataset.jsonl"

    with dataset_path.open("w", encoding="utf-8") as fh:
        for idx in range(samples):
            cards = []
            parts = [
                TextPart(
                    text=(
                        "Answer with ONLY the exact CODE value (no extra words). "
                        "Inspect these cards carefully:\n"
                    )
                )
            ]
            for j in range(images_per_sample):
                color_name, rgb = PALETTE[(idx + j) % len(PALETTE)]
                shape = shapes[(idx + j) % len(shapes)]
                code = f"{rng.randint(1000, 9999)}"
                png = _render_card(code, color_name, rgb, shape)
                meta = asset_store.ingest_image_bytes(
                    png,
                    filename=f"s{idx}_c{j}_{code}.png",
                    content_type="image/png",
                )
                cards.append({"asset_id": meta.asset_id, "code": code, "color": color_name, "shape": shape})
                ordinal_word = f"card #{j + 1}"
                parts.append(TextPart(text=f"For {ordinal_word}, "))
                parts.append(
                    AssetPart(
                        asset_id=meta.asset_id,
                        modality="image",
                        fallback_text=f"the {ordinal_word} image",
                        label=f"card_{j + 1}",
                    )
                )
                parts.append(TextPart(text=" shows its shape and code. "))

            target_idx = rng.randrange(images_per_sample)
            target = cards[target_idx]
            parts.append(
                TextPart(
                    text=f"\nQuestion: What is the CODE printed on the {target['color']} {target['shape']} card?"
                )
            )

            conv = Conversation(
                conversation_id=f"synth_{idx:03d}",
                turns=[Turn(turn_id="t1", role="user", parts=parts)],
            )
            row = {
                "sample_id": f"synth_{idx:03d}",
                "conversation": conv.model_dump(mode="json"),
                "expected_answer": target["code"],
                "target_asset_id": target["asset_id"],
                "cards": cards,
            }
            fh.write(json.dumps(row) + "\n")

    return dataset_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic multi-image VLM benchmark.")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/datasets/synthetic_v1"))
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--images-per-sample", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    path = generate_dataset(
        args.out,
        samples=args.samples,
        images_per_sample=args.images_per_sample,
        seed=args.seed,
        data_dir=args.data_dir,
    )
    print(f"Wrote {args.samples} samples to {path}")


if __name__ == "__main__":
    main()
