"""Memory-safe eager-mode sliced attention probe and evaluator for Qwen2.5-VL on Colab T4.

Key P0 safeguard:
  Never accumulates [num_layers, B, H, L, L] in VRAM. Each decoder layer's self_attn hook
  slices attention weights strictly to `target_q_indices`, aggregates mass/entropy across
  each image's visual token span, detaches to CPU, and replaces the returned attn_weights
  with `None` so the [1, H, L, L] tensor is freed before the next layer executes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Sequence

from core.assets import AssetStore
from training.config import PINNED_PIXELS
from training.dataset import compiled_turns_to_qwen_messages, load_compiled_samples
from training.masking import find_visual_token_spans


def classify_prediction(
    prediction: str,
    expected_answer: str,
    distractor_answers: Sequence[str],
) -> tuple[bool, bool]:
    """Return `(exact_match, is_attribute_swap)` using word-boundary matching."""
    pred_clean = prediction.strip()
    exp_clean = expected_answer.strip()
    if not exp_clean:
        return False, False

    exact = bool(re.search(rf"(?<!\w){re.escape(exp_clean)}(?!\w)", pred_clean, re.IGNORECASE))
    if exact:
        return True, False

    for d in distractor_answers:
        dc = str(d).strip()
        if dc and dc.lower() != exp_clean.lower():
            if re.search(rf"(?<!\w){re.escape(dc)}(?!\w)", pred_clean, re.IGNORECASE):
                return False, True
    return False, False


def aggregate_attention_by_spans(
    attn_slice: Any,
    visual_spans: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    """Aggregate `[H, Q, L]` attention weights over image token spans."""
    if hasattr(attn_slice, "detach"):
        data = attn_slice.detach().float().cpu().tolist()
    else:
        data = attn_slice

    num_images = len(visual_spans)
    num_heads = len(data)
    if num_heads == 0 or num_images == 0:
        return {
            "num_heads": num_heads,
            "num_images": num_images,
            "mean_mass_per_image": [],
            "mean_total_visual_mass": 0.0,
            "mean_normalized_entropy": 0.0,
            "per_head_entropy": [],
        }

    accum_image_mass = [0.0] * num_images
    total_visual_mass_sum = 0.0
    per_head_entropy: list[float] = []
    log_n = math.log(num_images) if num_images > 1 else 1.0
    total_hq = 0

    for h in range(num_heads):
        head_queries = data[h]
        head_ent_sum = 0.0
        num_q = len(head_queries)
        for q_row in head_queries:
            masses = [float(sum(q_row[s:e])) for (s, e) in visual_spans]
            tot = sum(masses)
            total_visual_mass_sum += tot
            total_hq += 1
            for k, m in enumerate(masses):
                accum_image_mass[k] += m

            if tot > 1e-12 and num_images > 1:
                ent = 0.0
                for m in masses:
                    p = m / tot
                    if p > 1e-12:
                        ent -= p * math.log(p)
                head_ent_sum += ent / log_n
        per_head_entropy.append(round(head_ent_sum / max(1, num_q), 5))

    denom = max(1, total_hq)
    return {
        "num_heads": num_heads,
        "num_images": num_images,
        "mean_mass_per_image": [round(m / denom, 6) for m in accum_image_mass],
        "mean_total_visual_mass": round(total_visual_mass_sum / denom, 6),
        "mean_normalized_entropy": round(sum(per_head_entropy) / max(1, len(per_head_entropy)), 5),
        "per_head_entropy": per_head_entropy,
    }


def _find_decoder_layers(model: Any) -> list[Any]:
    candidates = [
        lambda m: m.base_model.model.model.layers,
        lambda m: m.model.layers,
        lambda m: m.model.language_model.layers,
        lambda m: m.base_model.model.model.language_model.layers,
    ]
    for getter in candidates:
        try:
            layers = getter(model)
            if layers is not None and len(layers) > 0:
                return list(layers)
        except AttributeError:
            continue
    raise RuntimeError("Could not locate decoder layers for attention hooks.")


def evaluate_and_probe(
    *,
    model_id: str,
    eval_dataset: Path,
    layout: str,
    indexing: str,
    out_jsonl: Path,
    adapter_dir: Path | None = None,
    job_name: str = "eval",
    data_dir: Path = Path("data"),
    rendition_profile: str = "max1568_rgb_q85_whitebg",
    min_pixels: int = PINNED_PIXELS,
    max_pixels: int = PINNED_PIXELS,
    quantize: str = "4bit",
    max_new_tokens: int = 16,
    eval_seeds: Sequence[int | None] = (None,),
    probe_attention: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run greedy generation + memory-safe eager attention probing on Colab T4."""
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    compute_dtype = torch.float16
    bnb_config = None
    if quantize == "4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    tokenizer = processor.tokenizer
    image_pad_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")

    # P0: Load strictly in eager mode when probing attention so weights materialize
    attn_impl = "eager" if probe_attention else "sdpa"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        attn_implementation=attn_impl,
        device_map="auto",
    )
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    layers = _find_decoder_layers(model) if probe_attention else []
    asset_store = AssetStore(data_dir)
    device = next(model.parameters()).device
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # Resume support within a single eval file: skip already written (sample_id, seed)
    completed_keys: set[tuple[str, Any]] = set()
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                prev = json.loads(ln)
                completed_keys.add((prev["sample_id"], prev.get("permutation_seed")))
            except Exception:
                continue

    by_n: dict[int, dict[str, int]] = {}
    by_task: dict[str, dict[str, int]] = {}

    for seed in eval_seeds:
        samples = load_compiled_samples(
            eval_dataset,
            layout=layout,
            indexing=indexing,
            rendition_profile=rendition_profile,
            permutation_seed=seed,
            limit=limit,
        )

        for sample in samples:
            if (sample["sample_id"], seed) in completed_keys:
                continue

            messages, images = compiled_turns_to_qwen_messages(
                sample["compiled_turns"],
                asset_store,
                rendition_profile,
                assistant_answer=None,
            )
            prompt_str = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(
                text=[prompt_str],
                images=images if images else None,
                padding=True,
                return_tensors="pt",
            )
            input_ids_list = inputs["input_ids"][0].tolist()
            visual_spans = find_visual_token_spans(input_ids_list, image_pad_token_id)

            seq_len = len(input_ids_list)
            target_q_indices = list(range(max(0, seq_len - 4), seq_len))
            inputs_dev = {k: v.to(device) for k, v in inputs.items()}

            layer_summaries: list[dict[str, Any]] = []
            if probe_attention:
                handles = []

                def _make_hook(layer_idx: int):
                    def _hook(_module, _args, output):
                        if not isinstance(output, tuple) or len(output) < 2:
                            raise RuntimeError(
                                f"Layer {layer_idx} self_attn did not return (attn_out, attn_weights)."
                            )
                        attn_out, attn_weights = output[0], output[1]
                        if layer_idx == 0 and attn_weights is None:
                            raise RuntimeError(
                                "Layer 0 attn_weights is None! Ensure attn_implementation='eager' and output_attentions=True."
                            )
                        if attn_weights is not None:
                            sliced = attn_weights[0, :, target_q_indices, :]
                            summary = aggregate_attention_by_spans(sliced, visual_spans)
                            summary["layer"] = layer_idx
                            layer_summaries.append(summary)
                        return (attn_out, None) + output[2:]

                    return _hook

                for li, layer in enumerate(layers):
                    handles.append(layer.self_attn.register_forward_hook(_make_hook(li)))

                try:
                    with torch.no_grad():
                        try:
                            model(**inputs_dev, output_attentions=True, use_cache=False, logits_to_keep=1)
                        except TypeError:
                            model(**inputs_dev, output_attentions=True, use_cache=False)
                finally:
                    for h in handles:
                        h.remove()

            with torch.no_grad():
                gen_ids = model.generate(
                    **inputs_dev,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                )
            gen_tail = gen_ids[0, seq_len:]
            pred = tokenizer.decode(gen_tail, skip_special_tokens=True).strip()
            expected = sample["expected_answer"]
            exact, is_swap = classify_prediction(pred, expected, sample.get("distractor_answers", []))

            n_img = int(sample["n_images"])
            task_type = str(sample.get("task_type", "unknown"))

            for bucket_map, key in ((by_n, n_img), (by_task, task_type)):
                bucket_map.setdefault(key, {"ok": 0, "swap": 0, "total": 0})
                bucket_map[key]["total"] += 1
                if exact:
                    bucket_map[key]["ok"] += 1
                if is_swap:
                    bucket_map[key]["swap"] += 1

            mean_ent = (
                sum(ls["mean_normalized_entropy"] for ls in layer_summaries) / max(1, len(layer_summaries))
                if layer_summaries
                else None
            )
            # Store compact per-layer scalar entropy to keep JSONL lean across massive sweeps
            compact_layers = [
                {
                    "layer": ls["layer"],
                    "entropy": ls["mean_normalized_entropy"],
                    "visual_mass": ls["mean_total_visual_mass"],
                }
                for ls in layer_summaries
            ]

            row = {
                "job_name": job_name,
                "sample_id": sample["sample_id"],
                "task_type": task_type,
                "n_images": n_img,
                "layout": layout,
                "indexing": indexing,
                "permutation_seed": seed,
                "adapter_dir": str(adapter_dir) if adapter_dir else None,
                "expected_answer": expected,
                "prediction": pred,
                "exact_match": exact,
                "attribute_swap": is_swap,
                "seq_len": seq_len,
                "mean_layer_entropy": round(mean_ent, 5) if mean_ent is not None else None,
                "layer_profile": compact_layers,
            }
            with out_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                os.fsync(fh.fileno())

            del inputs_dev, gen_ids
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary = {
        "job_name": job_name,
        "adapter_dir": str(adapter_dir) if adapter_dir else "base",
        "layout": layout,
        "indexing": indexing,
        "accuracy_by_n": {
            str(k): {
                "ok": v["ok"],
                "swap": v["swap"],
                "total": v["total"],
                "acc": round(v["ok"] / max(1, v["total"]), 4),
            }
            for k, v in sorted(by_n.items())
        },
        "accuracy_by_task": {
            k: {
                "ok": v["ok"],
                "swap": v["swap"],
                "total": v["total"],
                "acc": round(v["ok"] / max(1, v["total"]), 4),
            }
            for k, v in sorted(by_task.items())
        },
    }
    print(f"[EVAL DONE] {json.dumps(summary, indent=2)}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Memory-safe eager attention probe & evaluator.")
    parser.add_argument("--job-name", default="eval")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--eval-dataset", type=Path, required=True)
    parser.add_argument("--layout", choices=["interleaved", "batched_prefix"], required=True)
    parser.add_argument("--indexing", choices=["none", "explicit_tags"], default="explicit_tags")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eval-seeds", type=str, nargs="*", default=None)
    parser.add_argument("--no-probe", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.eval_seeds:
        seeds: list[int | None] = [
            None if s.lower() == "none" else int(s) for s in args.eval_seeds
        ]
    else:
        seeds = [None]
    evaluate_and_probe(
        job_name=args.job_name,
        model_id=args.model_id,
        adapter_dir=args.adapter_dir,
        eval_dataset=args.eval_dataset,
        layout=args.layout,
        indexing=args.indexing,
        data_dir=args.data_dir,
        out_jsonl=args.out,
        eval_seeds=seeds,
        probe_attention=not args.no_probe,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
