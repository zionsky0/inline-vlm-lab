"""Resumable multi-arm Colab T4 experimental suite orchestrator.

Presets:
  quick    — ~20-30 min T4 pilot (2 arms, 1 epoch, 4 eval jobs)
  standard — ~1.5-2 hr T4 study  (3 arms, 2 epochs, 8 eval jobs incl. cross-layout transfer)
  massive  — ~4-6 hr T4 marathon (3 arms, 2 epochs, N=2..10 OOD, 10 eval jobs x 2 perm seeds)

Every stage writes an fsync'd `.done` / `done.flag` sentinel on Drive, so if Colab
disconnects mid-run, re-running skips every completed arm and eval job automatically.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from training.dataset import generate_curriculum
from training.train import is_arm_completed


@dataclass(frozen=True)
class SuitePreset:
    name: str
    train_per_n: int
    eval_per_n: int
    train_counts: tuple[int, ...]
    eval_counts: tuple[int, ...]
    epochs: int
    grad_accum: int
    arms: tuple[str, ...]
    eval_seeds: tuple[int | None, ...]
    eval_matrix: tuple[tuple[str, str | None, str, str], ...]
    # (job_name, adapter_arm_or_None, eval_layout, eval_indexing)


PRESETS: dict[str, SuitePreset] = {
    "quick": SuitePreset(
        name="quick",
        train_per_n=12,
        eval_per_n=4,
        train_counts=(2, 4, 6),
        eval_counts=(2, 4, 6, 8),
        epochs=1,
        grad_accum=8,
        arms=("model_a_interleaved_indexed", "model_b_batched_indexed"),
        eval_seeds=(None,),
        eval_matrix=(
            ("base_interleaved_idx", None, "interleaved", "explicit_tags"),
            ("base_batched_idx", None, "batched_prefix", "explicit_tags"),
            ("model_a_on_interleaved", "model_a_interleaved_indexed", "interleaved", "explicit_tags"),
            ("model_b_on_batched", "model_b_batched_indexed", "batched_prefix", "explicit_tags"),
        ),
    ),
    "standard": SuitePreset(
        name="standard",
        train_per_n=30,
        eval_per_n=8,
        train_counts=(2, 4, 6),
        eval_counts=(2, 4, 6, 8, 10),
        epochs=2,
        grad_accum=8,
        arms=(
            "model_a_interleaved_indexed",
            "model_b_batched_indexed",
            "model_c_interleaved_unindexed",
        ),
        eval_seeds=(None,),
        eval_matrix=(
            ("base_interleaved_none", None, "interleaved", "none"),
            ("base_interleaved_idx", None, "interleaved", "explicit_tags"),
            ("base_batched_none", None, "batched_prefix", "none"),
            ("base_batched_idx", None, "batched_prefix", "explicit_tags"),
            ("model_a_on_interleaved_idx", "model_a_interleaved_indexed", "interleaved", "explicit_tags"),
            ("model_a_transfer_batched_idx", "model_a_interleaved_indexed", "batched_prefix", "explicit_tags"),
            ("model_b_on_batched_idx", "model_b_batched_indexed", "batched_prefix", "explicit_tags"),
            ("model_b_transfer_interleaved_idx", "model_b_batched_indexed", "interleaved", "explicit_tags"),
            ("model_c_on_interleaved_none", "model_c_interleaved_unindexed", "interleaved", "none"),
        ),
    ),
    "massive": SuitePreset(
        name="massive",
        train_per_n=55,
        eval_per_n=10,
        train_counts=(2, 4, 6),
        eval_counts=(2, 4, 6, 8, 10),
        epochs=2,
        grad_accum=8,
        arms=(
            "model_a_interleaved_indexed",
            "model_b_batched_indexed",
            "model_c_interleaved_unindexed",
        ),
        eval_seeds=(None,),
        eval_matrix=(
            # Base 2x2 factorial floor
            ("base_interleaved_none", None, "interleaved", "none"),
            ("base_interleaved_idx", None, "interleaved", "explicit_tags"),
            ("base_batched_none", None, "batched_prefix", "none"),
            ("base_batched_idx", None, "batched_prefix", "explicit_tags"),
            # Model A (interleaved + tags): in-layout + cross-layout transfer + unindexed robustness
            ("model_a_on_interleaved_idx", "model_a_interleaved_indexed", "interleaved", "explicit_tags"),
            ("model_a_transfer_batched_idx", "model_a_interleaved_indexed", "batched_prefix", "explicit_tags"),
            ("model_a_on_interleaved_none", "model_a_interleaved_indexed", "interleaved", "none"),
            # Model B (batched + tags): in-layout + cross-layout transfer
            ("model_b_on_batched_idx", "model_b_batched_indexed", "batched_prefix", "explicit_tags"),
            ("model_b_transfer_interleaved_idx", "model_b_batched_indexed", "interleaved", "explicit_tags"),
            # Model C (interleaved unindexed): pure positional adjacency + transfer to tagged
            ("model_c_on_interleaved_none", "model_c_interleaved_unindexed", "interleaved", "none"),
            ("model_c_on_interleaved_idx", "model_c_interleaved_unindexed", "interleaved", "explicit_tags"),
        ),
    ),
}


def _fsync_touch(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, indent=2) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _run_subprocess(cmd: list[str]) -> None:
    print(f"\n[EXEC] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def run_suite(
    *,
    preset_name: str,
    exp_root: Path,
    model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    seed: int = 42,
    unfreeze_merger: bool = False,
    skip_smoke: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    preset = PRESETS[preset_name]
    exp_root.mkdir(parents=True, exist_ok=True)
    dataset_dir = exp_root / "dataset"
    data_dir = exp_root / "data"
    eval_dir = exp_root / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)

    plan = {
        "preset": preset.name,
        "model_id": model_id,
        "exp_root": str(exp_root),
        "train_counts": list(preset.train_counts),
        "eval_counts": list(preset.eval_counts),
        "train_per_n": preset.train_per_n,
        "eval_per_n": preset.eval_per_n,
        "epochs": preset.epochs,
        "arms": list(preset.arms),
        "eval_jobs": [j[0] for j in preset.eval_matrix],
        "eval_seeds": list(preset.eval_seeds),
    }
    print(f"[SUITE PLAN]\n{json.dumps(plan, indent=2)}")
    if dry_run:
        return plan

    # Stage 1: Generate deterministic 4-task curriculum (once per exp_root)
    train_jsonl = dataset_dir / "train.jsonl"
    eval_jsonl = dataset_dir / "eval.jsonl"
    ds_done = dataset_dir / "dataset.done"
    if not ds_done.is_file():
        generate_curriculum(
            dataset_dir,
            train_samples_per_n=preset.train_per_n,
            eval_samples_per_n=preset.eval_per_n,
            train_counts=list(preset.train_counts),
            eval_counts=list(preset.eval_counts),
            seed=seed,
            data_dir=data_dir,
        )
        _fsync_touch(ds_done, plan)
    else:
        print(f"[SKIP] Dataset already exists at {dataset_dir}")

    py = sys.executable

    # Stage 2: Mandatory 2-step smoke test (verifies pinned 256 tokens/img & loss-mask decode)
    smoke_done = exp_root / "smoke.done"
    if not skip_smoke and not smoke_done.is_file():
        _run_subprocess(
            [
                py,
                "-m",
                "training.train",
                "--arm",
                preset.arms[0],
                "--model-id",
                model_id,
                "--dataset",
                str(train_jsonl),
                "--data-dir",
                str(data_dir),
                "--output-root",
                str(exp_root / "_smoke_tmp"),
                "--quantize",
                "4bit",
                "--dtype",
                "fp16",
                "--smoke-test",
                "--max-steps",
                "2",
            ]
        )
        _fsync_touch(smoke_done, {"ok": True})

    # Stage 3: Resumable multi-arm QLoRA training
    for arm in preset.arms:
        arm_dir = exp_root / arm
        if is_arm_completed(arm_dir):
            print(f"[SKIP] Training arm '{arm}' already completed.")
            continue
        cmd = [
            py,
            "-m",
            "training.train",
            "--arm",
            arm,
            "--model-id",
            model_id,
            "--dataset",
            str(train_jsonl),
            "--data-dir",
            str(data_dir),
            "--output-root",
            str(exp_root),
            "--quantize",
            "4bit",
            "--dtype",
            "fp16",
            "--epochs",
            str(preset.epochs),
            "--grad-accum",
            str(preset.grad_accum),
            "--seed",
            str(seed),
        ]
        if unfreeze_merger:
            cmd.append("--unfreeze-merger")
        _run_subprocess(cmd)

    # Stage 4: Full cross-layout, OOD & attention-probe evaluation matrix
    for job_name, adapter_arm, layout, indexing in preset.eval_matrix:
        done_file = eval_dir / f"{job_name}.done"
        out_jsonl = eval_dir / f"{job_name}.jsonl"
        if done_file.is_file():
            print(f"[SKIP] Eval job '{job_name}' already completed.")
            continue

        cmd = [
            py,
            "-m",
            "core.providers.hf_probe",
            "--job-name",
            job_name,
            "--model-id",
            model_id,
            "--eval-dataset",
            str(eval_jsonl),
            "--layout",
            layout,
            "--indexing",
            indexing,
            "--data-dir",
            str(data_dir),
            "--out",
            str(out_jsonl),
        ]
        if adapter_arm is not None:
            cmd += ["--adapter-dir", str(exp_root / adapter_arm / "adapter")]
        seed_args = ["none" if s is None else str(s) for s in preset.eval_seeds]
        cmd += ["--eval-seeds"] + seed_args

        _run_subprocess(cmd)
        _fsync_touch(done_file, {"job_name": job_name, "out_jsonl": str(out_jsonl)})

    # Stage 5: Analyze results & emit report.md + PNG figures
    _run_subprocess([py, "-m", "training.analyze", "--exp-root", str(exp_root)])
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable T4 experimental suite orchestrator.")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="massive")
    parser.add_argument("--exp-root", type=Path, required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unfreeze-merger", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_suite(
        preset_name=args.preset,
        exp_root=args.exp_root,
        model_id=args.model_id,
        seed=args.seed,
        unfreeze_merger=args.unfreeze_merger,
        skip_smoke=args.skip_smoke,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
