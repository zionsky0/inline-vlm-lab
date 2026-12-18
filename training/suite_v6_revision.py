"""Revision Suite (v6): Mechanistic Interventions, Target Grounding, Oracle Controls, & High-Power MuirBench.

Addresses all experimental and mechanistic critiques on a single 16 GB Colab T4 GPU (4-bit NF4, fp16):
  - Exp A (Causal Flow vs. MRoPE Rotary Distance, Study 1 n=190):
      Evaluates `Qwen2.5-VL-3B-Instruct` across 8 controlled arms holding visual tokens fixed:
        * `s1_qwen3b_interleaved_idx` (`I-Idx`, delta_pos=0)
        * `s1_qwen3b_posgap256_idx`   (`I-Idx` + delta_pos=+256 MRoPE boundary intervention; identical input_ids & causal mask)
        * `s1_qwen3b_posgap1024_idx`  (`I-Idx` + delta_pos=+1024 MRoPE boundary intervention; identical input_ids & causal mask)
        * `s1_qwen3b_batched_prefix_idx` (`B-Pre-Idx`, Gallery -> Text)
        * `s1_qwen3b_batched_suffix_idx` (`B-Suf-Idx`, Text -> Gallery; full leftward causal instruction availability on images)
        * `s1_qwen3b_interleaved_none` (`I-None`)
        * `s1_qwen3b_batched_prefix_none` (`B-Pre-None`)
        * `s1_qwen3b_batched_suffix_none` (`B-Suf-None`)
  - Exp B (Target-Image Attention Grounding vs. Entropy, Study 1 n=190):
      Records per-layer `image_masses`, `target_image_mass`, `target_image_share`, `head_query_top1_target_acc`,
      `layer_top1_is_target`, `visual_mass`, and `entropy` across `Qwen2.5-VL-3B`, `SmolVLM2-2.2B` (n=190),
      and `LLaVA-Interleave-7B` (matched N in {2,4} subset, n=70).
  - Exp C (Oracle-Operand Text-Only Arithmetic Control, Study 3 n=240):
      Replaces every Study 3 rendered plate/receipt/card with lossless ground-truth ASCII text while preserving
      the exact `2x2` (`Inline Oracle` vs. `Prefix [IMG_k] Oracle` x `CoT` vs. `Direct`) structure on
      `Qwen2.5-VL-3B-Instruct` and `Qwen2.5-VL-7B-Instruct`.
  - Exp D (Within-Model Reasoning-Budget Study on Natural Images, MuirBench n=240):
      Evaluates `Qwen2.5-VL-3B-Instruct` and `Qwen2.5-VL-7B-Instruct` on the exact 240 Study 5 items under
      matched-hardware Direct MCQ (`max_new_tokens=32`) vs. Zero-Shot CoT (`max_new_tokens=256`), logging
      exact BPE `gen_tokens` and per-item `latency_ms`.
  - Exp E (High-Power MuirBench Natural-Image Expansion, per_task=60, up to n=720):
      Scales stratified 12-task `MUIRBENCH` by 3x across all 4 `2x2` arms on `Qwen2.5-VL-3B-Instruct`,
      `Qwen2.5-VL-7B-Instruct`, and `SmolVLM2-2.2B-Instruct`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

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
from core.providers.hf_probe import (
    aggregate_attention_by_spans,
    classify_prediction,
    install_qwen_mrope_posgap,
    score_cot_operands,
)
from core.providers.vlm_probe import (
    _detect_arch_family,
    _locate_decoder_layers,
    _prepare_prompt_and_images,
    _resolve_image_token_id,
)
from training.config import PINNED_PIXELS
from training.dataset import generate_curriculum, load_compiled_samples
from training.dataset_v3_cot import generate_v3_cot_curriculum
from training.dataset_v5_muirbench import generate_muirbench_slice
from training.masking import find_visual_token_spans


def _fsync_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(data, indent=2) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _reconstruct_v3_oracle_asset_map(
    *,
    train_per_bucket: int = 2,
    eval_base_per_bucket: int = 10,
    train_counts: list[int] = [3, 4, 5],
    eval_counts: list[int] = [3, 5, 7, 9],
    seed: int = 100,
    data_dir: Path,
) -> dict[str, str]:
    """Deterministically replay the Study 3 RNG (`seed=100`) to map every `asset_id` to its exact oracle text."""
    from training.dataset_v2 import _render_prog_card, _render_receipt, _render_svhn_plate

    rng = random.Random(seed)
    store = AssetStore(data_dir)
    oracle_map: dict[str, str] = {}

    def _replay_svhn(split: str, n: int, idx: int) -> None:
        vals = [rng.randint(2, 19) for _ in range(n)]
        ops = [rng.choice(["+", "-", "*"]) for _ in range(n - 1)]
        if "-" not in ops and "*" not in ops:
            ops[0] = "-"
        for j, v in enumerate(vals):
            png = _render_svhn_plate(rng, v, rng.randint(10, 99), rng.randint(1, 9))
            meta = store.ingest_image_bytes(
                png,
                filename=f"v2_svhn_{split}_n{n}_{idx}_{j}_{v}.png",
                content_type="image/png",
            )
            oracle_map[meta.asset_id] = f"[Plate center={v}]"

    def _replay_receipt(split: str, n: int, idx: int) -> None:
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
            oracle_map[meta.asset_id] = f"[Receipt {code}: SUB={sub}, TAX={tax}, TIP={tip}, TOT={sub + tax + tip}]"
        rng.sample(range(n), 3)
        rng.choice([("TAX", "TIP", "TAX"), ("TIP", "TAX", "SUB"), ("TOT", "SUB", "TIP")])

    def _replay_prog(split: str, n: int, idx: int) -> None:
        init_val = rng.randint(3, 15)
        start_meta = store.ingest_image_bytes(
            _render_prog_card("START", init_val),
            filename=f"v2_prog_{split}_n{n}_{idx}_start.png",
            content_type="image/png",
        )
        oracle_map[start_meta.asset_id] = f"[Card: START {init_val}]"
        kinds = ["ADD", "SUB", "MUL"]
        for j in range(n - 1):
            k = kinds[(idx + j) % 3] if j < 2 else rng.choice(kinds)
            operand = rng.randint(2, 6) if k == "MUL" else rng.randint(2, 14)
            meta = store.ingest_image_bytes(
                _render_prog_card(k, operand),
                filename=f"v2_prog_{split}_n{n}_{idx}_s{j}_{k}_{operand}.png",
                content_type="image/png",
            )
            oracle_map[meta.asset_id] = f"[Card: {k} {operand}]"

    replay_fns = [("svhn_arith", _replay_svhn), ("receipt_audit", _replay_receipt), ("visual_program", _replay_prog)]
    for _, fn in replay_fns:
        for n in train_counts:
            for idx in range(train_per_bucket):
                fn("train", n, idx)
    for _, fn in replay_fns:
        for n in eval_counts:
            for idx in range(eval_base_per_bucket):
                fn("eval", n, idx)

    return oracle_map


def build_oracle_v3_datasets(
    v3_eval_jsonl: Path,
    out_dir: Path,
    *,
    data_dir: Path,
    train_per_bucket: int = 2,
    eval_base_per_bucket: int = 10,
    train_counts: list[int] = [3, 4, 5],
    eval_counts: list[int] = [3, 5, 7, 9],
    seed: int = 100,
) -> dict[str, Path]:
    """Build text-only Oracle-Operand Study 3 eval JSONLs (`cot` & `direct` x `interleaved` & `batched_prefix`).

    First compiles each multimodal Conversation with `CompileConfig(layout=..., indexing='explicit_tags')`,
    then replaces every `CompiledAssetPart(asset_id)` with its lossless ASCII oracle representation.
    This guarantees identical `[IMG_k]` pointer syntax and non-commutative structure with 0% visual OCR error.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    oracle_map = _reconstruct_v3_oracle_asset_map(
        train_per_bucket=train_per_bucket,
        eval_base_per_bucket=eval_base_per_bucket,
        train_counts=train_counts,
        eval_counts=eval_counts,
        seed=seed,
        data_dir=data_dir,
    )
    src_rows = [json.loads(ln) for ln in v3_eval_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Verify 100% asset coverage and exact receipt-field consistency against target_text!
    for r in src_rows:
        conv = Conversation.model_validate(r["conversation"])
        asset_parts = [p for p in conv.turns[0].parts if isinstance(p, AssetPart)]
        for ap in asset_parts:
            assert ap.asset_id in oracle_map, f"Missing oracle mapping for asset_id={ap.asset_id}"
        if r["task_type"] == "receipt_audit":
            # Verify every queried R<slot>.<FIELD>=<val> in target_text matches the reconstructed receipt!
            for slot_s, field_name, val_s in re.findall(r"R(\d+)\.([A-Z]+)=(\d+)", r["target_text"]):
                slot_idx = int(slot_s) - 1
                oracle_txt = oracle_map[asset_parts[slot_idx].asset_id]
                assert f"{field_name}={val_s}" in oracle_txt, (
                    f"Oracle mismatch on {r['sample_id']}: expected {field_name}={val_s} in {oracle_txt}"
                )

    outputs: dict[str, Path] = {}
    for mode in ("cot", "direct"):
        for layout in ("interleaved", "batched_prefix"):
            key = f"oracle_{mode}_{'interleaved' if layout == 'interleaved' else 'batched'}_idx"
            out_p = out_dir / f"{key}.jsonl"
            with out_p.open("w", encoding="utf-8") as fh:
                for r in src_rows:
                    conv = Conversation.model_validate(r["conversation"])
                    if mode == "direct":
                        # Replace CoT trace instruction with strict direct-integer instruction
                        first_part = conv.turns[0].parts[0]
                        assert isinstance(first_part, TextPart)
                        txt = first_part.text
                        if r["task_type"] == "svhn_arith":
                            txt = (
                                "Read the center integer on each street plate. "
                                "Evaluate strictly left-to-right (no PEMDAS). "
                                "Reply with ONLY 'Answer: <integer>'. Do not show intermediate steps.\n"
                            )
                        elif r["task_type"] == "receipt_audit":
                            txt = (
                                "Audit these receipts carefully. "
                                "Reply with ONLY 'Answer: <integer>'. Do not show intermediate steps.\n"
                            )
                        elif r["task_type"] == "visual_program":
                            txt = (
                                "Execute this visual program strictly in step order from the initial state. "
                                "Reply with ONLY 'Answer: <integer>'. Do not show intermediate steps.\n"
                                "Initial state: "
                            )
                        conv.turns[0].parts[0] = TextPart(text=txt)

                    compiled = compile_conversation(
                        conv,
                        CompileConfig(layout=layout, indexing="explicit_tags"),  # type: ignore[arg-type]
                    )
                    text_chunks: list[str] = []
                    for p in compiled[0].parts:
                        if isinstance(p, CompiledTextPart):
                            text_chunks.append(p.text)
                        elif isinstance(p, CompiledAssetPart):
                            text_chunks.append(oracle_map[p.asset_id])
                    merged_text = "".join(text_chunks)

                    oracle_conv = Conversation(
                        conversation_id=r["sample_id"],
                        turns=[Turn(turn_id="t1", role="user", parts=[TextPart(text=merged_text)])],
                    )
                    rec = dict(r)
                    rec["n_images"] = 0
                    rec["oracle_layout"] = layout
                    rec["oracle_mode"] = mode
                    rec["conversation"] = oracle_conv.model_dump(mode="json")
                    fh.write(json.dumps(rec) + "\n")
            outputs[key] = out_p
    return outputs


def build_muirbench_cot_dataset(muir_eval_jsonl: Path, out_jsonl: Path) -> Path:
    """Create a 1:1 paired Chain-of-Thought version of a MuirBench IR JSONL slice."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    direct_prefix = (
        "Answer the following multiple-choice question. "
        "Respond directly with ONLY 'Answer: <letter>' (for example, 'Answer: A'). "
        "Do not include any explanation.\n\n"
    )
    cot_prefix = (
        "Answer the following multiple-choice question. "
        "First reason step by step in 2-4 concise sentences comparing the relevant images and options, "
        "then conclude on a final line with 'Answer: <letter>' (for example, 'Answer: A').\n\n"
    )
    rows = [json.loads(ln) for ln in muir_eval_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in rows:
            rec = json.loads(json.dumps(r))
            parts = rec["conversation"]["turns"][0]["parts"]
            assert parts and parts[0]["type"] == "text"
            if parts[0]["text"].startswith(direct_prefix):
                parts[0]["text"] = cot_prefix + parts[0]["text"][len(direct_prefix) :]
            else:
                parts[0]["text"] = cot_prefix + parts[0]["text"]
            fh.write(json.dumps(rec) + "\n")
    return out_jsonl


def run_model_job_group(
    *,
    model_id: str,
    jobs: list[dict[str, Any]],
    data_dir: Path,
    eval_dir: Path,
    rendition_profile: str = "max1568_rgb_q85_whitebg",
) -> None:
    """Load `model_id` ONCE in 4-bit NF4 and execute all pending jobs for that model cleanly."""
    pending_jobs = [j for j in jobs if not (eval_dir / f"{j['job_name']}.done").is_file()]
    if not pending_jobs:
        print(f"[MODEL GROUP SKIP] All {len(jobs)} jobs for {model_id} already done.", flush=True)
        return

    import gc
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

    print(f"\n[LOADING MODEL] {model_id} (family={family}, pending_jobs={len(pending_jobs)})...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id, **proc_kwargs)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    image_token_id = _resolve_image_token_id(tokenizer, family)

    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        dtype=torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    model.eval()
    layers = _locate_decoder_layers(model)
    num_layers = len(layers)
    is_7b = "7b" in model_id.lower()
    max_probe_seq_len = 2250 if family == "llava_chatml" else (2850 if is_7b else 5200)

    asset_store = AssetStore(data_dir)
    device = next(model.parameters()).device

    for j_cfg in pending_jobs:
        job_name = str(j_cfg["job_name"])
        dataset_p = Path(j_cfg["eval_dataset"])
        layout = str(j_cfg["layout"])
        indexing = str(j_cfg["indexing"])
        answer_mode = str(j_cfg["answer_mode"])
        max_new_tokens = int(j_cfg["max_new_tokens"])
        probe_attention = bool(j_cfg.get("probe", False))
        position_gap = int(j_cfg.get("position_gap", 0))
        max_probe_images = int(j_cfg.get("max_probe_images", 10))
        max_n_images_filter = j_cfg.get("max_n_images_filter")

        out_jsonl = eval_dir / f"{job_name}.jsonl"
        done_file = eval_dir / f"{job_name}.done"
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
            dataset_p,
            layout=layout,
            indexing=indexing,
            rendition_profile=rendition_profile,
            permutation_seed=None,
        )
        if max_n_images_filter is not None:
            samples = [s for s in samples if int(s["n_images"]) <= int(max_n_images_filter)]

        pending = [s for s in samples if s["sample_id"] not in completed_ids]
        print(
            f"\n[JOB START] {job_name} | model={model_id} | layout={layout} | indexing={indexing} "
            f"| mode={answer_mode} | max_new={max_new_tokens} | probe={probe_attention} "
            f"| posgap={position_gap} | pending={len(pending)}/{len(samples)}",
            flush=True,
        )

        # Fast batched SDPA path when neither probing attention nor injecting MRoPE position gaps
        if not probe_attention and position_gap == 0 and len(pending) > 1:
            by_img_count: dict[int, list[dict[str, Any]]] = {}
            for s in pending:
                by_img_count.setdefault(int(s["n_images"]), []).append(s)

            ok_count = 0
            total_count = 0
            for n_im_key in sorted(by_img_count.keys()):
                grp = by_img_count[n_im_key]
                if n_im_key == 0:
                    bsz = 8 if is_7b else 16
                elif family == "llava_chatml":
                    bsz = 2 if n_im_key <= 4 else 1
                elif is_7b:
                    bsz = 4 if n_im_key <= 5 else 2
                else:
                    bsz = 8 if n_im_key <= 6 else 4

                for start_i in range(0, len(grp), bsz):
                    chunk = grp[start_i : start_i + bsz]
                    b_prompts: list[str] = []
                    b_nested_imgs: list[list[Any]] = []
                    b_flat_imgs: list[Any] = []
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

                    padded_len = int(inputs["input_ids"].shape[1])
                    inputs_dev = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
                    for obj in (model, getattr(model, "model", None)):
                        if obj is not None and hasattr(obj, "rope_deltas"):
                            obj.rope_deltas = None

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        gen_ids = model.generate(
                            **inputs_dev,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            use_cache=True,
                        )
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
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
                            "twin_group_id": sample.get("twin_group_id"),
                            "muir_idx": sample.get("muir_idx"),
                            "counterpart_idx": sample.get("counterpart_idx"),
                            "task_type": task_type,
                            "prompt_topology": sample.get("prompt_topology"),
                            "n_images": int(sample["n_images"]),
                            "layout": str(j_cfg.get("logical_layout", layout)),
                            "indexing": indexing,
                            "position_gap": position_gap,
                            "target_slot": sample.get("target_slot"),
                            "expected_answer": expected,
                            "prediction": pred,
                            "answer_mode": answer_mode,
                            "exact_match": exact,
                            "attribute_swap": is_swap,
                            "operand_exact_match": op_exact,
                            "operand_slot_acc": op_slot_acc,
                            "max_new_tokens": max_new_tokens,
                            "gen_tokens": bpe_gen_tokens,
                            "latency_ms": per_item_ms,
                            "seq_len": padded_len,
                            "mean_layer_entropy": None,
                            "layer_profile": [],
                        }
                        with out_jsonl.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(row) + "\n")
                            fh.flush()
                            os.fsync(fh.fileno())

                    if total_count % 40 < bsz or total_count == len(pending):
                        print(
                            f"  [{job_name}] {total_count}/{len(pending)} "
                            f"acc={ok_count / max(1, total_count) * 100:.1f}% (last_ms={per_item_ms})",
                            flush=True,
                        )
                    del inputs_dev, gen_ids
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        else:
            # Per-sample eager probe and/or MRoPE position-ID gap intervention path
            verified_posgap = False
            ok_count = 0
            total_count = 0
            posgap_ctx = (
                install_qwen_mrope_posgap(model, image_pad_token_id=image_token_id, gap_delta=position_gap)
                if position_gap != 0
                else install_qwen_mrope_posgap(model, image_pad_token_id=image_token_id, gap_delta=0)
            )
            with posgap_ctx as posgap_state:
                for idx_s, sample in enumerate(pending):
                    for obj in (model, getattr(model, "model", None)):
                        if obj is not None and hasattr(obj, "rope_deltas"):
                            obj.rope_deltas = None

                    prompt_str, images = _prepare_prompt_and_images(
                        sample["compiled_turns"], processor, family, asset_store, rendition_profile
                    )
                    inputs = processor(
                        text=[prompt_str],
                        images=images if images else None,
                        padding=True,
                        return_tensors="pt",
                    )
                    input_ids_list = inputs["input_ids"][0].tolist()
                    visual_spans = find_visual_token_spans(input_ids_list, image_token_id)
                    seq_len = len(input_ids_list)
                    target_q_indices = list(range(max(0, seq_len - 4), seq_len))
                    target_slot = sample.get("target_slot")
                    inputs_dev = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

                    layer_summaries: list[dict[str, Any]] = []
                    do_probe_this = (
                        probe_attention
                        and (len(images) <= max_probe_images)
                        and (seq_len <= max_probe_seq_len)
                    )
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
                            print(
                                f"  [PROBE OOM SKIP] {job_name} sample={sample['sample_id']} seq_len={seq_len}",
                                flush=True,
                            )
                        finally:
                            for h in handles:
                                h.remove()
                            if hasattr(model, "set_attn_implementation"):
                                model.set_attn_implementation("sdpa")
                            else:
                                model.config._attn_implementation = "sdpa"
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()

                    for obj in (model, getattr(model, "model", None)):
                        if obj is not None and hasattr(obj, "rope_deltas"):
                            obj.rope_deltas = None

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        gen_ids = model.generate(
                            **inputs_dev,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            use_cache=True,
                        )
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                    if position_gap != 0 and not verified_posgap:
                        assert posgap_state["call_count"] > 0, (
                            f"MRoPE position_gap={position_gap} failed: get_rope_index was never intercepted!"
                        )
                        print(
                            f"[POSGAP GUARD OK] {job_name} gap={position_gap} calls={posgap_state['call_count']}",
                            flush=True,
                        )
                        verified_posgap = True

                    gen_tail = gen_ids[0, seq_len:]
                    pred = tokenizer.decode(gen_tail, skip_special_tokens=True).strip()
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
                    if total_count % 25 == 0 or idx_s == len(pending) - 1:
                        print(
                            f"  [{job_name}] {total_count}/{len(pending)} "
                            f"acc={ok_count / max(1, total_count) * 100:.1f}%",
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
                        "twin_group_id": sample.get("twin_group_id"),
                        "muir_idx": sample.get("muir_idx"),
                        "counterpart_idx": sample.get("counterpart_idx"),
                        "task_type": task_type,
                        "prompt_topology": sample.get("prompt_topology"),
                        "n_images": int(sample["n_images"]),
                        "layout": str(j_cfg.get("logical_layout", layout)),
                        "indexing": indexing,
                        "position_gap": position_gap,
                        "target_slot": target_slot,
                        "expected_answer": expected,
                        "prediction": pred,
                        "answer_mode": answer_mode,
                        "exact_match": exact,
                        "attribute_swap": is_swap,
                        "operand_exact_match": op_exact,
                        "operand_slot_acc": op_slot_acc,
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
        acc = round(sum(1 for r in all_rows if r["exact_match"]) / max(1, len(all_rows)), 4)
        _fsync_json(done_file, {"job_name": job_name, "samples": len(all_rows), "acc": acc})
        print(f"[JOB DONE] {job_name}: samples={len(all_rows)} acc={acc * 100:.2f}%", flush=True)

    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_v6_plan(exp_root: Path, *, muir_expanded_per_task: int = 60) -> dict[str, Any]:
    s1_eval = exp_root / "dataset_s1" / "eval.jsonl"
    oracle_dir = exp_root / "dataset_v3_oracle"
    muir240_direct = exp_root / "dataset_muir240" / "eval.jsonl"
    muir240_cot = exp_root / "dataset_muir240" / "eval_cot.jsonl"
    muir720_direct = exp_root / "dataset_muir720" / "eval.jsonl"

    qwen3b = "Qwen/Qwen2.5-VL-3B-Instruct"
    qwen7b = "Qwen/Qwen2.5-VL-7B-Instruct"
    smolvlm2 = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
    llava7b = "llava-hf/llava-interleave-qwen-7b-hf"

    groups: dict[str, list[dict[str, Any]]] = {
        qwen3b: [
            # Exp A & B: Causal Flow (`batched_suffix`), MRoPE PosGap (+256, +1024), & Target Grounding (Study 1 n=190)
            {"job_name": "s1_qwen3b_interleaved_idx", "eval_dataset": str(s1_eval), "layout": "interleaved", "indexing": "explicit_tags", "answer_mode": "direct", "max_new_tokens": 24, "probe": True, "position_gap": 0, "max_probe_images": 10},
            {"job_name": "s1_qwen3b_posgap256_idx", "eval_dataset": str(s1_eval), "layout": "interleaved", "indexing": "explicit_tags", "answer_mode": "direct", "max_new_tokens": 24, "probe": True, "position_gap": 256, "max_probe_images": 10},
            {"job_name": "s1_qwen3b_posgap1024_idx", "eval_dataset": str(s1_eval), "layout": "interleaved", "indexing": "explicit_tags", "answer_mode": "direct", "max_new_tokens": 24, "probe": True, "position_gap": 1024, "max_probe_images": 10},
            {"job_name": "s1_qwen3b_batched_prefix_idx", "eval_dataset": str(s1_eval), "layout": "batched_prefix", "indexing": "explicit_tags", "answer_mode": "direct", "max_new_tokens": 24, "probe": True, "position_gap": 0, "max_probe_images": 10},
            {"job_name": "s1_qwen3b_batched_suffix_idx", "eval_dataset": str(s1_eval), "layout": "batched_suffix", "indexing": "explicit_tags", "answer_mode": "direct", "max_new_tokens": 24, "probe": True, "position_gap": 0, "max_probe_images": 10},
            {"job_name": "s1_qwen3b_interleaved_none", "eval_dataset": str(s1_eval), "layout": "interleaved", "indexing": "none", "answer_mode": "direct", "max_new_tokens": 24, "probe": False, "position_gap": 0, "max_probe_images": 10},
            {"job_name": "s1_qwen3b_batched_prefix_none", "eval_dataset": str(s1_eval), "layout": "batched_prefix", "indexing": "none", "answer_mode": "direct", "max_new_tokens": 24, "probe": False, "position_gap": 0, "max_probe_images": 10},
            {"job_name": "s1_qwen3b_batched_suffix_none", "eval_dataset": str(s1_eval), "layout": "batched_suffix", "indexing": "none", "answer_mode": "direct", "max_new_tokens": 24, "probe": False, "position_gap": 0, "max_probe_images": 10},
            # Exp C: Oracle-Operand Text-Only Arithmetic Control (Study 3 n=240)
            {"job_name": "oracle_qwen3b_cot_interleaved_idx", "eval_dataset": str(oracle_dir / "oracle_cot_interleaved_idx.jsonl"), "layout": "interleaved", "logical_layout": "interleaved", "indexing": "none", "answer_mode": "cot", "max_new_tokens": 192, "probe": False},
            {"job_name": "oracle_qwen3b_cot_batched_idx", "eval_dataset": str(oracle_dir / "oracle_cot_batched_idx.jsonl"), "layout": "interleaved", "logical_layout": "batched_prefix", "indexing": "none", "answer_mode": "cot", "max_new_tokens": 192, "probe": False},
            {"job_name": "oracle_qwen3b_direct_interleaved_idx", "eval_dataset": str(oracle_dir / "oracle_direct_interleaved_idx.jsonl"), "layout": "interleaved", "logical_layout": "interleaved", "indexing": "none", "answer_mode": "direct", "max_new_tokens": 24, "probe": False},
            {"job_name": "oracle_qwen3b_direct_batched_idx", "eval_dataset": str(oracle_dir / "oracle_direct_batched_idx.jsonl"), "layout": "interleaved", "logical_layout": "batched_prefix", "indexing": "none", "answer_mode": "direct", "max_new_tokens": 24, "probe": False},
            # Exp D: Within-Model Reasoning-Budget Study on MuirBench (n=240, matched batching & T4 hardware)
            {"job_name": "muir240_direct_qwen3b_interleaved_idx", "eval_dataset": str(muir240_direct), "layout": "interleaved", "indexing": "explicit_tags", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
            {"job_name": "muir240_direct_qwen3b_batched_idx", "eval_dataset": str(muir240_direct), "layout": "batched_prefix", "indexing": "explicit_tags", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
            {"job_name": "muir240_direct_qwen3b_interleaved_none", "eval_dataset": str(muir240_direct), "layout": "interleaved", "indexing": "none", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
            {"job_name": "muir240_direct_qwen3b_batched_none", "eval_dataset": str(muir240_direct), "layout": "batched_prefix", "indexing": "none", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
            {"job_name": "muir240_cot_qwen3b_interleaved_idx", "eval_dataset": str(muir240_cot), "layout": "interleaved", "indexing": "explicit_tags", "answer_mode": "mcq", "max_new_tokens": 256, "probe": False},
            {"job_name": "muir240_cot_qwen3b_batched_idx", "eval_dataset": str(muir240_cot), "layout": "batched_prefix", "indexing": "explicit_tags", "answer_mode": "mcq", "max_new_tokens": 256, "probe": False},
            {"job_name": "muir240_cot_qwen3b_interleaved_none", "eval_dataset": str(muir240_cot), "layout": "interleaved", "indexing": "none", "answer_mode": "mcq", "max_new_tokens": 256, "probe": False},
            {"job_name": "muir240_cot_qwen3b_batched_none", "eval_dataset": str(muir240_cot), "layout": "batched_prefix", "indexing": "none", "answer_mode": "mcq", "max_new_tokens": 256, "probe": False},
            # Exp E: High-Power MuirBench Natural-Image Expansion (per_task=60, up to n=720)
            {"job_name": "muir720_qwen3b_interleaved_idx", "eval_dataset": str(muir720_direct), "layout": "interleaved", "indexing": "explicit_tags", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
            {"job_name": "muir720_qwen3b_batched_idx", "eval_dataset": str(muir720_direct), "layout": "batched_prefix", "indexing": "explicit_tags", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
            {"job_name": "muir720_qwen3b_interleaved_none", "eval_dataset": str(muir720_direct), "layout": "interleaved", "indexing": "none", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
            {"job_name": "muir720_qwen3b_batched_none", "eval_dataset": str(muir720_direct), "layout": "batched_prefix", "indexing": "none", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
        ],
        smolvlm2: [
            # Exp B: Target-Image Grounding on 1D-RoPE SmolVLM2-2.2B (Study 1 n=190)
            {"job_name": "s1_smolvlm2_interleaved_idx", "eval_dataset": str(s1_eval), "layout": "interleaved", "indexing": "explicit_tags", "answer_mode": "direct", "max_new_tokens": 24, "probe": True, "max_probe_images": 10},
            {"job_name": "s1_smolvlm2_batched_prefix_idx", "eval_dataset": str(s1_eval), "layout": "batched_prefix", "indexing": "explicit_tags", "answer_mode": "direct", "max_new_tokens": 24, "probe": True, "max_probe_images": 10},
            {"job_name": "s1_smolvlm2_batched_suffix_idx", "eval_dataset": str(s1_eval), "layout": "batched_suffix", "indexing": "explicit_tags", "answer_mode": "direct", "max_new_tokens": 24, "probe": True, "max_probe_images": 10},
            # Exp E: High-Power MuirBench Expansion on SmolVLM2-2.2B
            {"job_name": "muir720_smolvlm2_interleaved_idx", "eval_dataset": str(muir720_direct), "layout": "interleaved", "indexing": "explicit_tags", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
            {"job_name": "muir720_smolvlm2_batched_idx", "eval_dataset": str(muir720_direct), "layout": "batched_prefix", "indexing": "explicit_tags", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
            {"job_name": "muir720_smolvlm2_interleaved_none", "eval_dataset": str(muir720_direct), "layout": "interleaved", "indexing": "none", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
            {"job_name": "muir720_smolvlm2_batched_none", "eval_dataset": str(muir720_direct), "layout": "batched_prefix", "indexing": "none", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
        ],
        llava7b: [
            # Exp B: Target-Image Grounding on LLaVA-Interleave-7B (matched N in {2,4} subset = 70 items, resolving entropy vs accuracy paradox!)
            {"job_name": "s1_llava7b_n24_interleaved_idx", "eval_dataset": str(s1_eval), "layout": "interleaved", "indexing": "explicit_tags", "answer_mode": "direct", "max_new_tokens": 24, "probe": True, "max_probe_images": 4, "max_n_images_filter": 4},
            {"job_name": "s1_llava7b_n24_batched_prefix_idx", "eval_dataset": str(s1_eval), "layout": "batched_prefix", "indexing": "explicit_tags", "answer_mode": "direct", "max_new_tokens": 24, "probe": True, "max_probe_images": 4, "max_n_images_filter": 4},
        ],
        qwen7b: [
            # Exp C: Oracle-Operand Text-Only Arithmetic Control on 7B (Study 3 n=240)
            {"job_name": "oracle_qwen7b_cot_interleaved_idx", "eval_dataset": str(oracle_dir / "oracle_cot_interleaved_idx.jsonl"), "layout": "interleaved", "logical_layout": "interleaved", "indexing": "none", "answer_mode": "cot", "max_new_tokens": 192, "probe": False},
            {"job_name": "oracle_qwen7b_cot_batched_idx", "eval_dataset": str(oracle_dir / "oracle_cot_batched_idx.jsonl"), "layout": "interleaved", "logical_layout": "batched_prefix", "indexing": "none", "answer_mode": "cot", "max_new_tokens": 192, "probe": False},
            {"job_name": "oracle_qwen7b_direct_interleaved_idx", "eval_dataset": str(oracle_dir / "oracle_direct_interleaved_idx.jsonl"), "layout": "interleaved", "logical_layout": "interleaved", "indexing": "none", "answer_mode": "direct", "max_new_tokens": 24, "probe": False},
            {"job_name": "oracle_qwen7b_direct_batched_idx", "eval_dataset": str(oracle_dir / "oracle_direct_batched_idx.jsonl"), "layout": "interleaved", "logical_layout": "batched_prefix", "indexing": "none", "answer_mode": "direct", "max_new_tokens": 24, "probe": False},
            # Exp D: Within-Model Reasoning-Budget Study on MuirBench 7B (n=240, matched batching & T4 hardware)
            {"job_name": "muir240_direct_qwen7b_interleaved_idx", "eval_dataset": str(muir240_direct), "layout": "interleaved", "indexing": "explicit_tags", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
            {"job_name": "muir240_direct_qwen7b_batched_idx", "eval_dataset": str(muir240_direct), "layout": "batched_prefix", "indexing": "explicit_tags", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
            {"job_name": "muir240_direct_qwen7b_interleaved_none", "eval_dataset": str(muir240_direct), "layout": "interleaved", "indexing": "none", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
            {"job_name": "muir240_direct_qwen7b_batched_none", "eval_dataset": str(muir240_direct), "layout": "batched_prefix", "indexing": "none", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
            {"job_name": "muir240_cot_qwen7b_interleaved_idx", "eval_dataset": str(muir240_cot), "layout": "interleaved", "indexing": "explicit_tags", "answer_mode": "mcq", "max_new_tokens": 256, "probe": False},
            {"job_name": "muir240_cot_qwen7b_batched_idx", "eval_dataset": str(muir240_cot), "layout": "batched_prefix", "indexing": "explicit_tags", "answer_mode": "mcq", "max_new_tokens": 256, "probe": False},
            {"job_name": "muir240_cot_qwen7b_interleaved_none", "eval_dataset": str(muir240_cot), "layout": "interleaved", "indexing": "none", "answer_mode": "mcq", "max_new_tokens": 256, "probe": False},
            {"job_name": "muir240_cot_qwen7b_batched_none", "eval_dataset": str(muir240_cot), "layout": "batched_prefix", "indexing": "none", "answer_mode": "mcq", "max_new_tokens": 256, "probe": False},
            # Exp E: High-Power MuirBench Expansion on 7B (per_task=60, up to n=720)
            {"job_name": "muir720_qwen7b_interleaved_idx", "eval_dataset": str(muir720_direct), "layout": "interleaved", "indexing": "explicit_tags", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
            {"job_name": "muir720_qwen7b_batched_idx", "eval_dataset": str(muir720_direct), "layout": "batched_prefix", "indexing": "explicit_tags", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
            {"job_name": "muir720_qwen7b_interleaved_none", "eval_dataset": str(muir720_direct), "layout": "interleaved", "indexing": "none", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
            {"job_name": "muir720_qwen7b_batched_none", "eval_dataset": str(muir720_direct), "layout": "batched_prefix", "indexing": "none", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
        ],
    }

    return {
        "study": "v6_revision_experiments",
        "exp_root": str(exp_root),
        "muir_expanded_per_task": muir_expanded_per_task,
        "total_jobs": sum(len(v) for v in groups.values()),
        "model_groups": groups,
    }


def prepare_v6_datasets(exp_root: Path, *, muir_expanded_per_task: int = 60) -> None:
    data_dir = exp_root / "data"
    s1_dir = exp_root / "dataset_s1"
    v3_dir = exp_root / "dataset_v3_cot"
    oracle_dir = exp_root / "dataset_v3_oracle"
    muir240_dir = exp_root / "dataset_muir240"
    muir720_dir = exp_root / "dataset_muir720"

    if not (s1_dir / "s1.done").is_file():
        generate_curriculum(s1_dir, train_samples_per_n=2, eval_samples_per_n=10, seed=42, data_dir=data_dir)
        _fsync_json(s1_dir / "s1.done", {"done": True})

    if not (v3_dir / "v3.done").is_file():
        generate_v3_cot_curriculum(v3_dir, train_per_bucket=2, eval_base_per_bucket=10, seed=100, data_dir=data_dir)
        _fsync_json(v3_dir / "v3.done", {"done": True})

    if not (oracle_dir / "oracle.done").is_file():
        build_oracle_v3_datasets(
            v3_dir / "eval.jsonl",
            oracle_dir,
            data_dir=data_dir,
            train_per_bucket=2,
            eval_base_per_bucket=10,
            seed=100,
        )
        _fsync_json(oracle_dir / "oracle.done", {"done": True})

    if not (muir240_dir / "muir240.done").is_file():
        ep240 = generate_muirbench_slice(muir240_dir, per_task=20, max_images=8, seed=42, data_dir=data_dir)
        build_muirbench_cot_dataset(ep240, muir240_dir / "eval_cot.jsonl")
        _fsync_json(muir240_dir / "muir240.done", {"done": True})

    if not (muir720_dir / "muir720.done").is_file():
        generate_muirbench_slice(
            muir720_dir,
            per_task=muir_expanded_per_task,
            max_images=8,
            seed=42,
            data_dir=data_dir,
        )
        _fsync_json(muir720_dir / "muir720.done", {"done": True})


def run_v6_revision_suite(
    *,
    exp_root: Path,
    muir_expanded_per_task: int = 60,
    only_model: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    exp_root.mkdir(parents=True, exist_ok=True)
    plan = build_v6_plan(exp_root, muir_expanded_per_task=muir_expanded_per_task)
    if dry_run:
        return plan

    prepare_v6_datasets(exp_root, muir_expanded_per_task=muir_expanded_per_task)
    eval_dir = exp_root / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)
    data_dir = exp_root / "data"

    if only_model is not None:
        jobs = plan["model_groups"][only_model]
        run_model_job_group(model_id=only_model, jobs=jobs, data_dir=data_dir, eval_dir=eval_dir)
        return plan

    # Spawn one isolated subprocess per model family so weights load once per model and CUDA resets 100% cleanly!
    for model_id in plan["model_groups"]:
        cmd = [
            sys.executable,
            "-m",
            "training.suite_v6_revision",
            "--exp-root",
            str(exp_root),
            "--muir-expanded-per-task",
            str(muir_expanded_per_task),
            "--only-model",
            model_id,
        ]
        print(f"\n[V6 SUBPROCESS] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)

    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v6 revision experiments on Colab T4.")
    parser.add_argument("--exp-root", type=Path, required=True)
    parser.add_argument("--muir-expanded-per-task", type=int, default=60)
    parser.add_argument("--only-model", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_v6_revision_suite(
        exp_root=args.exp_root,
        muir_expanded_per_task=args.muir_expanded_per_task,
        only_model=args.only_model,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
