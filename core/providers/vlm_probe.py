"""Universal Cross-Architecture Open-Weight VLM Evaluator & Sliced Layer-Entropy Probe.

Supports controlled 2x2 factorial evaluation and memory-safe O(Q_target * L) eager-attention
entropy probing across both 3D-MRoPE and 1D-RoPE open-weight VLM families on 16 GB Colab T4:
  1. `Qwen/Qwen2.5-VL-3B-Instruct` & `Qwen/Qwen2.5-VL-7B-Instruct` (3D MRoPE, 256 tokens/image)
  2. `HuggingFaceTB/SmolVLM2-2.2B-Instruct` (1D RoPE Llama/SmolLM2 + SigLIP pixel-shuffle, 81 tokens/image, 24 layers)
  3. `llava-hf/llava-interleave-qwen-7b-hf` (1D RoPE Qwen2 + SigLIP patch MLP, 729 tokens/image, 28 layers)

P0 Integrity Guard against Broken HuggingFace Jinja Templates:
  `llava-hf/llava-interleave-qwen-7b-hf`'s bundled HF `chat_template` silently hoists all `<image>`
  placeholders to the user-message prefix (`<|im_start|>user\\n<image><image>\\n...`), destroying
  interleaved layouts! For LLaVA-Interleave/OneVision we serialize ChatML directly from `CompiledTurn.parts`
  preserving exact `<image>` cursor positions, and hard-assert on `input_ids` that `interleaved` runs
  contain intervening lexical tokens strictly between visual spans.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from core.assets import AssetStore
from core.ir import CompiledAssetPart, CompiledTextPart, CompiledTurn
from core.providers.hf_probe import (
    aggregate_attention_by_spans,
    classify_prediction,
    score_cot_operands,
)
from training.config import PINNED_PIXELS
from training.dataset import load_compiled_samples
from training.masking import find_visual_token_spans


def _detect_arch_family(model_id: str) -> str:
    low = model_id.lower()
    if "qwen2.5-vl" in low or "qwen2-vl" in low:
        return "qwen_vl"
    if "smolvlm" in low or "idefics3" in low:
        return "smolvlm"
    if "llava" in low:
        return "llava_chatml"
    raise ValueError(f"Unsupported open-weight VLM family for model_id={model_id}")


def _locate_decoder_layers(model: Any) -> list[Any]:
    getters = [
        lambda m: m.model.text_model.layers,
        lambda m: m.model.language_model.layers,
        lambda m: m.base_model.model.model.language_model.layers,
        lambda m: m.base_model.model.model.layers,
        lambda m: m.language_model.model.layers,
        lambda m: m.model.layers,
    ]
    for g in getters:
        try:
            cand = g(model)
            if cand is not None and len(cand) > 0:
                return list(cand)
        except AttributeError:
            continue
    raise RuntimeError("Unable to locate decoder layers for self_attn hooks.")


def _resolve_image_token_id(tokenizer: Any, family: str) -> int:
    candidates = {
        "qwen_vl": ["<|image_pad|>"],
        "smolvlm": ["<image>"],
        "llava_chatml": ["<image>"],
    }[family]
    for tok_str in candidates:
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if tid is not None and tid != getattr(tokenizer, "unk_token_id", None):
            return int(tid)
    raise RuntimeError(f"Could not resolve visual pad token ID for family={family}.")


def _prepare_prompt_and_images(
    compiled_turns: list[CompiledTurn],
    processor: Any,
    family: str,
    asset_store: AssetStore,
    rendition_profile: str,
) -> tuple[str, list[Image.Image]]:
    images: list[Image.Image] = []

    if family == "llava_chatml":
        # Direct ChatML serialization preserving exact inline <image> slots!
        blocks: list[str] = ["<|im_start|>system\nYou are a helpful assistant.<|im_end|>"]
        for turn in compiled_turns:
            segs: list[str] = []
            for p in turn.parts:
                if isinstance(p, CompiledTextPart):
                    segs.append(p.text)
                elif isinstance(p, CompiledAssetPart):
                    raw = asset_store.read_rendition_bytes(p.asset_id, rendition_profile)
                    images.append(Image.open(io.BytesIO(raw)).convert("RGB"))
                    segs.append("<image>")
            role_lbl = "assistant" if turn.role == "assistant" else ("system" if turn.role == "system" else "user")
            blocks.append(f"<|im_start|>{role_lbl}\n{''.join(segs)}<|im_end|>")
        blocks.append("<|im_start|>assistant\n")
        return "\n".join(blocks), images

    messages: list[dict[str, Any]] = []
    for turn in compiled_turns:
        content: list[dict[str, Any]] = []
        for p in turn.parts:
            if isinstance(p, CompiledTextPart):
                content.append({"type": "text", "text": p.text})
            elif isinstance(p, CompiledAssetPart):
                raw = asset_store.read_rendition_bytes(p.asset_id, rendition_profile)
                pil_im = Image.open(io.BytesIO(raw)).convert("RGB")
                images.append(pil_im)
                if family == "qwen_vl":
                    content.append({"type": "image", "image": pil_im})
                else:
                    content.append({"type": "image"})
        messages.append({"role": turn.role, "content": content})

    prompt_str = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return prompt_str, images


def evaluate_cross_arch(
    *,
    job_name: str,
    model_id: str,
    eval_dataset: Path,
    layout: str,
    indexing: str,
    out_jsonl: Path,
    data_dir: Path = Path("data"),
    rendition_profile: str = "max1568_rgb_q85_whitebg",
    max_new_tokens: int = 256,
    answer_mode: str = "cot",
    probe_attention: bool = True,
    max_probe_images: int = 8,
    limit: int | None = None,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    family = _detect_arch_family(model_id)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    proc_kwargs: dict[str, Any] = {}
    if family == "qwen_vl":
        proc_kwargs = {"min_pixels": PINNED_PIXELS, "max_pixels": PINNED_PIXELS}
    elif family == "smolvlm":
        proc_kwargs = {"do_image_splitting": False}

    processor = AutoProcessor.from_pretrained(model_id, **proc_kwargs)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    image_token_id = _resolve_image_token_id(tokenizer, family)

    # Load in SDPA by default; dynamically switch to eager ONLY during bounded-length prefill hook!
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        dtype=torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    model.eval()

    layers = _locate_decoder_layers(model) if probe_attention else []
    num_layers = len(layers)
    is_7b = "7b" in model_id.lower()
    if family == "llava_chatml":
        max_probe_seq_len = 2250
    elif is_7b:
        max_probe_seq_len = 2850
    else:
        max_probe_seq_len = 5200
    print(
        f"[VLM-PROBE INIT] job={job_name} model={model_id} family={family} "
        f"layout={layout} indexing={indexing} layers={num_layers} probe={probe_attention} max_probe_seq={max_probe_seq_len}",
        flush=True,
    )

    asset_store = AssetStore(data_dir)
    device = next(model.parameters()).device
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    completed_ids: set[str] = set()
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    completed_ids.add(json.loads(ln)["sample_id"])
                except Exception:
                    continue

    samples = load_compiled_samples(
        eval_dataset,
        layout=layout,
        indexing=indexing,
        rendition_profile=rendition_profile,
        permutation_seed=None,
        limit=limit,
    )

    verified_topology_guard = False
    ok_count = 0
    total_count = 0
    pending_samples = [s for s in samples if s["sample_id"] not in completed_ids]

    if not probe_attention and len(pending_samples) > 1:
        is_7b = "7b" in model_id.lower()
        by_img_count: dict[int, list[dict[str, Any]]] = {}
        for s in pending_samples:
            by_img_count.setdefault(int(s["n_images"]), []).append(s)

        for n_im_key in sorted(by_img_count.keys()):
            grp = by_img_count[n_im_key]
            if family == "llava_chatml":
                bsz = 2 if n_im_key <= 4 else 1
            elif is_7b:
                bsz = 4 if n_im_key <= 5 else 2
            else:
                bsz = 8 if n_im_key <= 6 else 4

            for start_i in range(0, len(grp), bsz):
                chunk = grp[start_i : start_i + bsz]
                b_prompts: list[str] = []
                b_nested_imgs: list[list[Image.Image]] = []
                b_flat_imgs: list[Image.Image] = []
                for sample in chunk:
                    p_str, ims = _prepare_prompt_and_images(
                        sample["compiled_turns"], processor, family, asset_store, rendition_profile
                    )
                    b_prompts.append(p_str)
                    b_nested_imgs.append(ims)
                    b_flat_imgs.extend(ims)

                if family == "smolvlm":
                    inputs = processor(
                        text=b_prompts,
                        images=b_nested_imgs if b_flat_imgs else None,
                        padding=True,
                        return_tensors="pt",
                    )
                else:
                    inputs = processor(
                        text=b_prompts,
                        images=b_flat_imgs if b_flat_imgs else None,
                        padding=True,
                        return_tensors="pt",
                    )

                if not verified_topology_guard and layout == "interleaved":
                    s0 = chunk[0]
                    if s0.get("prompt_topology") in ("inline_operator", "inline_interleaved"):
                        sp0 = find_visual_token_spans(inputs["input_ids"][0].tolist(), image_token_id)
                        if len(sp0) >= 2:
                            gaps = [sp0[k + 1][0] - sp0[k][1] for k in range(len(sp0) - 1)]
                            min_prose_gap = 4 if family == "smolvlm" else 3
                            assert max(gaps) >= min_prose_gap, f"TOPOLOGY GUARD FAILED on {model_id}: gaps={gaps}"
                            print(f"[TOPOLOGY GUARD OK] {model_id} spans={len(sp0)} max_gap={max(gaps)}", flush=True)
                            verified_topology_guard = True

                padded_len = int(inputs["input_ids"].shape[1])
                inputs_dev = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
                t0 = time.perf_counter()
                with torch.no_grad():
                    gen_ids = model.generate(
                        **inputs_dev,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                    )
                per_item_ms = round((time.perf_counter() - t0) * 1000.0 / max(1, len(chunk)), 2)

                for b_idx, sample in enumerate(chunk):
                    pred = tokenizer.decode(gen_ids[b_idx, padded_len:], skip_special_tokens=True).strip()
                    bpe_gen_tokens = len(tokenizer.encode(pred, add_special_tokens=False)) if pred else 0
                    expected = sample["expected_answer"]
                    exact, is_swap = classify_prediction(
                        pred, expected, sample.get("distractor_answers", []), answer_mode=answer_mode
                    )
                    task_type = str(sample.get("task_type", "unknown"))
                    op_exact, op_slot_acc = (
                        score_cot_operands(pred, task_type, sample.get("ground_truth_operands"))
                        if answer_mode == "cot"
                        else (None, None)
                    )
                    total_count += 1
                    if exact:
                        ok_count += 1
                    row = {
                        "job_name": job_name,
                        "model_id": model_id,
                        "arch_family": family,
                        "num_layers": num_layers,
                        "sample_id": sample["sample_id"],
                        "task_type": task_type,
                        "prompt_topology": sample.get("prompt_topology"),
                        "n_images": int(sample["n_images"]),
                        "layout": layout,
                        "indexing": indexing,
                        "permutation_seed": None,
                        "expected_answer": expected,
                        "prediction": pred,
                        "answer_mode": answer_mode,
                        "exact_match": exact,
                        "attribute_swap": is_swap,
                        "operand_exact_match": op_exact,
                        "operand_slot_acc": op_slot_acc,
                        "target_slot": sample.get("target_slot"),
                        "max_new_tokens": max_new_tokens,
                        "gen_tokens": bpe_gen_tokens,
                        "latency_ms": per_item_ms,
                        "seq_len": padded_len,
                        "num_visual_spans": int(sample["n_images"]),
                        "mean_layer_entropy": None,
                        "layer_profile": [],
                    }
                    with out_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row) + "\n")
                        fh.flush()
                        os.fsync(fh.fileno())

                print(
                    f"  [{job_name}] {total_count}/{len(pending_samples)} running_acc={ok_count / max(1, total_count) * 100:.1f}%",
                    flush=True,
                )
                del inputs_dev, gen_ids
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        all_rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        summary = {
            "job_name": job_name,
            "model_id": model_id,
            "arch_family": family,
            "num_layers": num_layers,
            "layout": layout,
            "indexing": indexing,
            "samples": len(all_rows),
            "acc": round(sum(1 for r in all_rows if r["exact_match"]) / max(1, len(all_rows)), 4),
        }
        print(f"[VLM-PROBE DONE] {json.dumps(summary)}", flush=True)
        return summary

    for idx_s, sample in enumerate(samples):
        if sample["sample_id"] in completed_ids:
            continue

        prompt_str, images = _prepare_prompt_and_images(
            sample["compiled_turns"],
            processor,
            family,
            asset_store,
            rendition_profile,
        )
        inputs = processor(
            text=[prompt_str],
            images=images if images else None,
            padding=True,
            return_tensors="pt",
        )
        input_ids_list = inputs["input_ids"][0].tolist()
        visual_spans = find_visual_token_spans(input_ids_list, image_token_id)

        # P0 Runtime Guard: verify physical inline token separation on interleaved prompts!
        topo = sample.get("prompt_topology")
        if (
            not verified_topology_guard
            and layout == "interleaved"
            and topo in ("inline_operator", "inline_interleaved")
            and len(visual_spans) >= 2
        ):
            gaps = [visual_spans[k + 1][0] - visual_spans[k][1] for k in range(len(visual_spans) - 1)]
            # Note: SmolVLM wraps each image in <fake_token_around_image><global-img>...<fake_token_around_image> (gap=3 without words),
            # so intervening prose words produce gap > 3 (or > 2 on Qwen/LLaVA).
            min_prose_gap = 4 if family == "smolvlm" else 3
            assert max(gaps) >= min_prose_gap, (
                f"TOPOLOGY GUARD FAILED on {model_id}: expected intervening lexical tokens between "
                f"visual_spans={visual_spans} (gaps={gaps}) in interleaved mode!"
            )
            print(
                f"[TOPOLOGY GUARD OK] {model_id} sample={sample['sample_id']} "
                f"spans={len(visual_spans)} max_gap={max(gaps)} seq_len={len(input_ids_list)}",
                flush=True,
            )
            verified_topology_guard = True

        seq_len = len(input_ids_list)
        target_q_indices = list(range(max(0, seq_len - 4), seq_len))
        target_slot = sample.get("target_slot")
        inputs_dev = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

        layer_summaries: list[dict[str, Any]] = []
        do_probe_this = probe_attention and (len(images) <= max_probe_images) and (seq_len <= max_probe_seq_len)
        if do_probe_this:
            handles = []

            def _make_hook(layer_idx: int):
                def _hook(_module, _args, output):
                    if isinstance(output, tuple) and len(output) >= 2 and output[1] is not None:
                        attn_out, attn_weights = output[0], output[1]
                        sliced = attn_weights[0, :, target_q_indices, :]
                        summary = aggregate_attention_by_spans(
                            sliced, visual_spans, target_slot=target_slot
                        )
                        summary["layer"] = layer_idx
                        layer_summaries.append(summary)
                        return (attn_out, None) + output[2:]
                    return output

                return _hook

            if hasattr(model, "set_attn_implementation"):
                model.set_attn_implementation("eager")
            else:
                model.config._attn_implementation = "eager"

            for li, layer in enumerate(layers):
                handles.append(layer.self_attn.register_forward_hook(_make_hook(li)))

            try:
                with torch.no_grad():
                    try:
                        model(**inputs_dev, output_attentions=True, use_cache=False, logits_to_keep=1)
                    except TypeError:
                        model(**inputs_dev, output_attentions=True, use_cache=False)
            except torch.OutOfMemoryError:
                layer_summaries.clear()
                print(f"  [PROBE OOM SKIP] {job_name} sample={sample['sample_id']} seq_len={seq_len}; falling back to SDPA generate", flush=True)
            finally:
                for h in handles:
                    h.remove()
                if hasattr(model, "set_attn_implementation"):
                    model.set_attn_implementation("sdpa")
                else:
                    model.config._attn_implementation = "sdpa"
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        t0 = time.perf_counter()
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs_dev,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        gen_tail = gen_ids[0, seq_len:]
        pred = tokenizer.decode(gen_tail, skip_special_tokens=True).strip()
        bpe_gen_tokens = len(tokenizer.encode(pred, add_special_tokens=False)) if pred else 0
        expected = sample["expected_answer"]
        exact, is_swap = classify_prediction(
            pred,
            expected,
            sample.get("distractor_answers", []),
            answer_mode=answer_mode,
        )
        task_type = str(sample.get("task_type", "unknown"))
        op_exact, op_slot_acc = (
            score_cot_operands(pred, task_type, sample.get("ground_truth_operands"))
            if answer_mode == "cot"
            else (None, None)
        )

        total_count += 1
        if exact:
            ok_count += 1
        if total_count % 20 == 0 or idx_s == len(samples) - 1:
            print(
                f"  [{job_name}] {total_count}/{len(samples) - len(completed_ids)} "
                f"running_acc={ok_count / max(1, total_count) * 100:.1f}%",
                flush=True,
            )

        mean_ent = (
            sum(ls["mean_normalized_entropy"] for ls in layer_summaries) / max(1, len(layer_summaries))
            if layer_summaries
            else None
        )
        compact_layers = [
            {
                "layer": ls["layer"],
                "depth_norm": round(ls["layer"] / max(1, num_layers - 1), 4),
                "entropy": ls["mean_normalized_entropy"],
                "visual_mass": ls["mean_total_visual_mass"],
                "image_masses": ls["mean_mass_per_image"],
                "target_image_mass": ls["target_image_mass"],
                "target_image_share": ls["target_image_share"],
                "head_query_top1_target_acc": ls["head_query_top1_target_acc"],
                "layer_top1_is_target": ls["layer_top1_is_target"],
            }
            for ls in layer_summaries
        ]

        row = {
            "job_name": job_name,
            "model_id": model_id,
            "arch_family": family,
            "num_layers": num_layers,
            "sample_id": sample["sample_id"],
            "task_type": task_type,
            "prompt_topology": topo,
            "n_images": int(sample["n_images"]),
            "layout": layout,
            "indexing": indexing,
            "permutation_seed": None,
            "expected_answer": expected,
            "prediction": pred,
            "answer_mode": answer_mode,
            "exact_match": exact,
            "attribute_swap": is_swap,
            "operand_exact_match": op_exact,
            "operand_slot_acc": op_slot_acc,
            "target_slot": target_slot,
            "max_new_tokens": max_new_tokens,
            "gen_tokens": bpe_gen_tokens,
            "latency_ms": latency_ms,
            "seq_len": seq_len,
            "num_visual_spans": len(visual_spans),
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

    all_rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    summary = {
        "job_name": job_name,
        "model_id": model_id,
        "arch_family": family,
        "num_layers": num_layers,
        "layout": layout,
        "indexing": indexing,
        "samples": len(all_rows),
        "acc": round(sum(1 for r in all_rows if r["exact_match"]) / max(1, len(all_rows)), 4),
    }
    print(f"[VLM-PROBE DONE] {json.dumps(summary)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Universal cross-architecture VLM evaluator & attention probe.")
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--eval-dataset", type=Path, required=True)
    parser.add_argument("--layout", choices=["interleaved", "batched_prefix", "batched_suffix"], required=True)
    parser.add_argument("--indexing", choices=["none", "explicit_tags"], default="explicit_tags")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--answer-mode", choices=["direct", "cot", "mcq"], default="cot")
    parser.add_argument("--max-probe-images", type=int, default=8)
    parser.add_argument("--no-probe", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    evaluate_cross_arch(
        job_name=args.job_name,
        model_id=args.model_id,
        eval_dataset=args.eval_dataset,
        layout=args.layout,
        indexing=args.indexing,
        out_jsonl=args.out,
        data_dir=args.data_dir,
        max_new_tokens=args.max_new_tokens,
        answer_mode=args.answer_mode,
        probe_attention=not args.no_probe,
        max_probe_images=args.max_probe_images,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
