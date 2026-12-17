"""Shared T4-first QLoRA training entrypoint for local RTX 3070 smoke tests and Colab T4.

Examples:
  Local 3070 smoke test (2 steps + all assertions):
    python -m training.train --arm model_a_interleaved --smoke-test --max-steps 2

  Colab T4 full run (Model A and Model B):
    python -m training.train --arm model_a_interleaved --output-root /content/drive/MyDrive/inline_vlm_runs/exp1
    python -m training.train --arm model_b_batched     --output-root /content/drive/MyDrive/inline_vlm_runs/exp1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

from core.assets import AssetStore
from training.config import TrainConfig, preset_for_arm
from training.dataset import compiled_turns_to_qwen_messages, load_compiled_samples
from training.masking import build_assistant_only_labels, find_visual_token_spans


def _fsync_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())


def _fsync_append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def done_flag_path(output_dir: Path) -> Path:
    return output_dir / "done.flag"


def is_arm_completed(output_dir: Path) -> bool:
    return done_flag_path(output_dir).is_file()


def run_training(cfg: TrainConfig, *, smoke_test: bool = False, force: bool = False) -> dict[str, Any]:
    """Train a single arm (Model A or Model B) with full P0/P1 safeguards."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    if is_arm_completed(cfg.output_dir) and not force and not smoke_test:
        print(f"[SKIP] {cfg.arm_name} already completed ({done_flag_path(cfg.output_dir)} exists).")
        return json.loads(done_flag_path(cfg.output_dir).read_text(encoding="utf-8"))

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    compute_dtype = torch.bfloat16 if cfg.dtype == "bf16" else torch.float16
    if cfg.dtype == "bf16" and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        print("[WARN] GPU does not natively support bf16 (e.g., Colab T4 sm_75); switching to fp16.")
        compute_dtype = torch.float16

    print(
        f"[INIT] arm={cfg.arm_name} layout={cfg.layout} indexing={cfg.indexing} "
        f"model={cfg.model_id} quantize={cfg.quantize} dtype={compute_dtype} "
        f"pixels={cfg.min_pixels}..{cfg.max_pixels}"
    )

    processor = AutoProcessor.from_pretrained(
        cfg.model_id,
        min_pixels=cfg.min_pixels,
        max_pixels=cfg.max_pixels,
    )
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    assistant_header_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    image_pad_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")

    bnb_config = None
    if cfg.quantize == "4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cfg.model_id,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        attn_implementation=cfg.attn_implementation,
        device_map="auto",
    )
    model.config.use_cache = False

    if cfg.quantize == "4bit":
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=cfg.gradient_checkpointing,
        )
    elif cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # Explicitly freeze vision encoder & merger before attaching LoRA
    for name, param in model.named_parameters():
        if cfg.freeze_vision_encoder and "visual" in name:
            if not cfg.freeze_merger and "merger" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=cfg.lora_target_modules,
    )
    model = get_peft_model(model, lora_cfg)

    # Re-enforce vision freeze in case any visual submodule matched a projection name
    for name, param in model.named_parameters():
        if cfg.freeze_vision_encoder and "visual" in name:
            if not cfg.freeze_merger and "merger" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[MODEL] trainable={trainable_params:,} / total={total_params:,} "
        f"({100.0 * trainable_params / total_params:.3f}%) "
        f"freeze_vision={cfg.freeze_vision_encoder} freeze_merger={cfg.freeze_merger}"
    )

    asset_store = AssetStore(cfg.data_dir)
    samples = load_compiled_samples(
        cfg.dataset_path,
        layout=cfg.layout,
        indexing=cfg.indexing,
        rendition_profile=cfg.rendition_profile,
        limit=4 if smoke_test else None,
    )
    if not samples:
        raise RuntimeError(f"No samples loaded from {cfg.dataset_path}")

    # Prefer paged 8-bit AdamW on T4/3070 to minimize optimizer VRAM
    try:
        import bitsandbytes as bnb  # type: ignore

        optimizer = bnb.optim.PagedAdamW8bit(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
    except Exception:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )

    use_scaler = compute_dtype == torch.float16 and torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = cfg.output_dir / "train_metrics.jsonl"
    _fsync_write_text(cfg.output_dir / "train_config.json", cfg.model_dump_json(indent=2))

    total_micro_steps = (
        cfg.max_steps * cfg.grad_accum_steps
        if cfg.max_steps > 0
        else len(samples) * cfg.num_epochs
    )
    total_opt_steps = max(1, math.ceil(total_micro_steps / cfg.grad_accum_steps))

    model.train()
    optimizer.zero_grad(set_to_none=True)
    device = next(model.parameters()).device

    opt_step = 0
    micro_step = 0
    running_loss = 0.0
    t0 = time.perf_counter()
    verified_first_batch = False

    for epoch in range(cfg.num_epochs):
        order = list(range(len(samples)))
        random.Random(cfg.seed + epoch).shuffle(order)

        for idx in order:
            sample = samples[idx]
            target_str = sample.get("target_text", sample["expected_answer"])
            messages, images = compiled_turns_to_qwen_messages(
                sample["compiled_turns"],
                asset_store,
                cfg.rendition_profile,
                assistant_answer=target_str,
            )
            prompt_str = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            batch = processor(
                text=[prompt_str],
                images=images if images else None,
                padding=True,
                return_tensors="pt",
            )

            input_ids_list = batch["input_ids"][0].tolist()
            labels_list = build_assistant_only_labels(
                input_ids_list,
                assistant_header_ids,
                pad_token_id=tokenizer.pad_token_id,
                image_pad_token_id=image_pad_token_id,
            )

            # P0 & P1 hard assertions on first batch (and every step in smoke_test)
            if not verified_first_batch or smoke_test:
                spans = find_visual_token_spans(input_ids_list, image_pad_token_id)
                assert len(spans) == len(images), (
                    f"Visual span count mismatch: found {len(spans)} spans for {len(images)} images."
                )
                for sp_i, (s, e) in enumerate(spans):
                    tok_count = e - s
                    assert tok_count == cfg.expected_tokens_per_image, (
                        f"Image {sp_i} produced {tok_count} visual tokens "
                        f"(expected pinned {cfg.expected_tokens_per_image}). Check min_pixels/max_pixels."
                    )
                unmasked_ids = [tok for tok in labels_list if tok != -100]
                decoded_target = tokenizer.decode(unmasked_ids, skip_special_tokens=True).strip()
                assert decoded_target == target_str.strip(), (
                    f"Loss mask decode mismatch: got '{decoded_target}', "
                    f"expected '{target_str.strip()}'."
                )
                print(
                    f"[ASSERT OK] sample={sample['sample_id']} imgs={len(images)} "
                    f"seq_len={len(input_ids_list)} visual_toks/img={cfg.expected_tokens_per_image} "
                    f"decoded_target='{decoded_target}'"
                )
                verified_first_batch = True

            batch = {k: v.to(device) for k, v in batch.items()}
            batch["labels"] = torch.tensor([labels_list], dtype=torch.long, device=device)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available(), dtype=compute_dtype):
                out = model(**batch)
                loss = out.loss / cfg.grad_accum_steps

            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(f"NaN/Inf loss encountered at micro_step={micro_step}.")

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * cfg.grad_accum_steps
            micro_step += 1

            if micro_step % cfg.grad_accum_steps == 0 or smoke_test:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    cfg.max_grad_norm,
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                avg_loss = running_loss / (1 if smoke_test else cfg.grad_accum_steps)
                running_loss = 0.0

                if opt_step % cfg.log_steps == 0 or smoke_test or opt_step == 1:
                    row = {
                        "arm": cfg.arm_name,
                        "epoch": epoch,
                        "step": opt_step,
                        "total_steps": total_opt_steps,
                        "loss": round(avg_loss, 5),
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                    }
                    print(f"[STEP {opt_step}/{total_opt_steps}] loss={avg_loss:.4f} elapsed={row['elapsed_s']}s")
                    _fsync_append_jsonl(metrics_path, row)

                if cfg.save_steps > 0 and opt_step % cfg.save_steps == 0 and not smoke_test:
                    ckpt_dir = cfg.output_dir / f"checkpoint-{opt_step}"
                    model.save_pretrained(ckpt_dir)

                if cfg.max_steps > 0 and opt_step >= cfg.max_steps:
                    break
        if cfg.max_steps > 0 and opt_step >= cfg.max_steps:
            break

    adapter_dir = cfg.output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)

    summary = {
        "arm": cfg.arm_name,
        "layout": cfg.layout,
        "indexing": cfg.indexing,
        "config_hash": cfg.config_hash(),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "opt_steps": opt_step,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "smoke_test": smoke_test,
        "adapter_dir": str(adapter_dir),
    }
    if not smoke_test:
        _fsync_write_text(done_flag_path(cfg.output_dir), json.dumps(summary, indent=2))
    print(f"[DONE] {json.dumps(summary)}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Shared T4-first QLoRA trainer for inline-vlm-lab.")
    parser.add_argument(
        "--arm",
        choices=[
            "model_a_interleaved_indexed",
            "model_b_batched_indexed",
            "model_c_interleaved_unindexed",
            "model_a_interleaved",
            "model_b_batched",
        ],
        required=True,
    )
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--dataset", type=Path, default=Path("benchmarks/datasets/t4_curriculum/train.jsonl"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("runs/t4_exp"))
    parser.add_argument("--quantize", choices=["4bit", "none"], default="4bit")
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unfreeze-merger", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = preset_for_arm(
        args.arm,
        dataset_path=args.dataset,
        data_dir=args.data_dir,
        output_root=args.output_root,
        unfreeze_merger=args.unfreeze_merger,
        model_id=args.model_id,
        quantize=args.quantize,
        dtype=args.dtype,
        num_epochs=args.epochs,
        max_steps=2 if (args.smoke_test and args.max_steps < 0) else args.max_steps,
        grad_accum_steps=1 if args.smoke_test else args.grad_accum,
        learning_rate=args.lr,
        seed=args.seed,
    )
    run_training(cfg, smoke_test=args.smoke_test, force=args.force)


if __name__ == "__main__":
    main()
