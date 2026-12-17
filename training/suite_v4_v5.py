"""Studies 4 & 5 Orchestrator: Cross-Architecture (1D-RoPE vs 3D-MRoPE) & Real-World MUIRBENCH.

Executes on Colab T4 (16 GB VRAM, 4-bit NF4, fp16):
  Part A — Study 4 Cross-Architecture 1D-RoPE vs. 3D-MRoPE Diagnostic & Layer-Entropy Localization:
    - Generates clean Study 1 diagnostic eval split (`N=190` across `N in {2,4,6,8,10}`, `seed=42`).
    - Runs 4-arm 2x2 factorial + full eager layer-entropy probing on:
        1. `HuggingFaceTB/SmolVLM2-2.2B-Instruct` (24L, 1D RoPE + SigLIP pixel-shuffle)
        2. `llava-hf/llava-interleave-qwen-7b-hf` (28L, 1D RoPE + SigLIP patch MLP, direct ChatML inline fix)
        3. `Qwen/Qwen2.5-VL-7B-Instruct` (28L, 3D MRoPE, 7B scale layer localization)
    - Also evaluates `SmolVLM2-2.2B` and `LLaVA-Interleave-7B` on Study 3 CoT (`v3_cot`, `N=240`).

  Part B — Study 5 Real-World 12-Task `MUIRBENCH` Multi-Image Benchmark (`N=240`, 20/task):
    - Ingests stratified counterbalanced `MUIRBENCH` slice (`inline_interleaved` vs `contiguous_gallery`).
    - Evaluates all 4 open-weight models across the 2x2 factorial (`interleaved` vs `batched_prefix` x
      `explicit_tags` vs `none`) with eager layer-entropy probing on the indexed arms!
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from training.analyze import bootstrap_ci, exact_mcnemar_pvalue
from training.dataset import generate_curriculum
from training.dataset_v3_cot import generate_v3_cot_curriculum
from training.dataset_v5_muirbench import generate_muirbench_slice


def _fsync_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(data, indent=2) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _run_cmd(cmd: list[str]) -> None:
    print(f"\n[V4-V5 EXEC] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def analyze_v4_v5(exp_root: Path) -> Path:
    eval_dir = exp_root / "evals"
    jobs: dict[str, list[dict[str, Any]]] = {}
    if eval_dir.is_dir():
        for p in sorted(eval_dir.glob("*.jsonl")):
            rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if rows:
                jobs[p.stem] = rows

    report_path = exp_root / "v4_v5_report.md"
    lines = [
        "# Studies 4 & 5 — Cross-Architecture (1D-RoPE vs 3D-MRoPE) & Real-World MUIRBENCH Report",
        "",
        "## 1. Per-Job Summary",
        "",
        "| Eval Job | Model | Samples | Overall Acc (95% CI) | Inline Topology Acc | Gallery Control Acc | Mean Layer Entropy |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    pct = lambda xs: f"{sum(xs)/len(xs)*100:.1f}% (n={len(xs)})" if xs else "—"

    for name, rows in jobs.items():
        accs = [1.0 if r.get("exact_match") else 0.0 for r in rows]
        m, lo, hi = bootstrap_ci(accs)
        inl = [1.0 if r.get("exact_match") else 0.0 for r in rows if r.get("prompt_topology") in ("inline_interleaved", "inline_operator")]
        gal = [1.0 if r.get("exact_match") else 0.0 for r in rows if r.get("prompt_topology") in ("contiguous_gallery", "post_gallery")]
        ents = [float(r["mean_layer_entropy"]) for r in rows if r.get("mean_layer_entropy") is not None]
        ent_s = f"{sum(ents)/len(ents):.4f}" if ents else "—"
        mid = str(rows[0].get("model_id") or rows[0].get("model") or "—")
        lines.append(
            f"| `{name}` | `{mid}` | {len(rows)} | {m*100:.1f}% [{lo*100:.1f}%, {hi*100:.1f}%] | {pct(inl)} | {pct(gal)} | {ent_s} |"
        )

    lines += [
        "",
        "## 2. Paired McNemar Tests (Overall & Stratified by Real-World Prompt Topology)",
        "",
        "| Prefix | Stratum | Paired N | Interleaved-Only | Batched-Only | Exact p-value |",
        "|---|---|---:|---:|---:|---:|",
    ]
    prefixes = sorted({
        k[: -len("_interleaved_idx")]
        for k in jobs
        if k.endswith("_interleaved_idx")
    } | {
        k[: -len("_interleaved_none")]
        for k in jobs
        if k.endswith("_interleaved_none")
    })

    for pref in sorted({k.rsplit("_interleaved_", 1)[0] for k in jobs if "_interleaved_" in k}):
        for suffix in ("idx", "none"):
            ka = f"{pref}_interleaved_{suffix}"
            kb = f"{pref}_batched_{suffix}"
            if ka not in jobs or kb not in jobs:
                continue
            for strat_lbl, fn in [
                ("All samples", lambda _r: True),
                ("Inline topology", lambda r: r.get("prompt_topology") in ("inline_interleaved", "inline_operator")),
                ("Contiguous gallery control", lambda r: r.get("prompt_topology") in ("contiguous_gallery", "post_gallery")),
            ]:
                ma = {r["sample_id"]: bool(r["exact_match"]) for r in jobs[ka] if fn(r)}
                mb = {r["sample_id"]: bool(r["exact_match"]) for r in jobs[kb] if fn(r)}
                ks = sorted(set(ma) & set(mb))
                if not ks:
                    continue
                ao = sum(1 for k in ks if ma[k] and not mb[k])
                bo = sum(1 for k in ks if mb[k] and not ma[k])
                lines.append(
                    f"| `{pref}` (`{suffix}`) | {strat_lbl} | {len(ks)} | {ao} | {bo} | {exact_mcnemar_pvalue(ao, bo):.4g} |"
                )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[V4-V5 REPORT WRITTEN] {report_path}", flush=True)
    return report_path


def run_v4_v5_suite(
    *,
    exp_root: Path,
    muir_per_task: int = 20,
    only_prepare_muir: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    exp_root.mkdir(parents=True, exist_ok=True)
    data_dir = exp_root / "data"
    eval_dir = exp_root / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)

    s1_dir = exp_root / "dataset_s1"
    v3_dir = exp_root / "dataset_v3_cot"
    muir_dir = exp_root / "dataset_muirbench"

    plan = {
        "study": "v4_cross_arch_and_v5_muirbench",
        "exp_root": str(exp_root),
        "muir_samples": 12 * muir_per_task,
        "models": [
            "Qwen/Qwen2.5-VL-3B-Instruct",
            "Qwen/Qwen2.5-VL-7B-Instruct",
            "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
            "llava-hf/llava-interleave-qwen-7b-hf",
        ],
    }
    if dry_run:
        return plan

    # 1. Build MUIRBENCH slice first (so it can also be downloaded locally for Gemini 3.5 Flash!)
    if not (muir_dir / "muir.done").is_file():
        generate_muirbench_slice(muir_dir, per_task=muir_per_task, max_images=8, seed=42, data_dir=data_dir)
        _fsync_json(muir_dir / "muir.done", plan)

    if only_prepare_muir:
        return plan

    # 2. Build Study 1 clean diagnostic split & Study 3 CoT eval split
    if not (s1_dir / "s1.done").is_file():
        generate_curriculum(s1_dir, train_samples_per_n=2, eval_samples_per_n=10, seed=42, data_dir=data_dir)
        _fsync_json(s1_dir / "s1.done", {"done": True})

    if not (v3_dir / "v3.done").is_file():
        generate_v3_cot_curriculum(v3_dir, train_per_bucket=2, eval_base_per_bucket=10, seed=100, data_dir=data_dir)
        _fsync_json(v3_dir / "v3.done", {"done": True})

    s1_eval = s1_dir / "eval.jsonl"
    v3_eval = v3_dir / "eval.jsonl"
    muir_eval = muir_dir / "eval.jsonl"
    py = sys.executable

    def _job(
        job_name: str,
        model_id: str,
        dataset_p: Path,
        layout: str,
        indexing: str,
        *,
        answer_mode: str,
        max_new_tokens: int,
        probe: bool,
        max_probe_images: int = 8,
    ) -> None:
        done_f = eval_dir / f"{job_name}.done"
        out_f = eval_dir / f"{job_name}.jsonl"
        if done_f.is_file():
            print(f"[SKIP] {job_name} already completed.", flush=True)
            return
        cmd = [
            py, "-m", "core.providers.vlm_probe",
            "--job-name", job_name,
            "--model-id", model_id,
            "--eval-dataset", str(dataset_p),
            "--layout", layout,
            "--indexing", indexing,
            "--data-dir", str(data_dir),
            "--out", str(out_f),
            "--answer-mode", answer_mode,
            "--max-new-tokens", str(max_new_tokens),
            "--max-probe-images", str(max_probe_images),
        ]
        if not probe:
            cmd.append("--no-probe")
        _run_cmd(cmd)
        _fsync_json(done_f, {"job_name": job_name})

    # === PART A: Study 4 Cross-Architecture Diagnostic + Layer-Entropy Localization (Study 1 N=190) ===
    cross_models_s1 = [
        ("smolvlm2_s1", "HuggingFaceTB/SmolVLM2-2.2B-Instruct", 10),
        ("llava7b_s1", "llava-hf/llava-interleave-qwen-7b-hf", 6),
        ("qwen7b_s1", "Qwen/Qwen2.5-VL-7B-Instruct", 8),
    ]
    for pref, mid, max_pi in cross_models_s1:
        _job(f"{pref}_interleaved_idx", mid, s1_eval, "interleaved", "explicit_tags", answer_mode="direct", max_new_tokens=24, probe=True, max_probe_images=max_pi)
        _job(f"{pref}_batched_idx", mid, s1_eval, "batched_prefix", "explicit_tags", answer_mode="direct", max_new_tokens=24, probe=True, max_probe_images=max_pi)
        _job(f"{pref}_interleaved_none", mid, s1_eval, "interleaved", "none", answer_mode="direct", max_new_tokens=24, probe=False)
        _job(f"{pref}_batched_none", mid, s1_eval, "batched_prefix", "none", answer_mode="direct", max_new_tokens=24, probe=False)

    # Also evaluate non-MRoPE models on Study 3 CoT (N=240)
    for pref, mid in [
        ("smolvlm2_cot", "HuggingFaceTB/SmolVLM2-2.2B-Instruct"),
        ("llava7b_cot", "llava-hf/llava-interleave-qwen-7b-hf"),
    ]:
        _job(f"{pref}_interleaved_idx", mid, v3_eval, "interleaved", "explicit_tags", answer_mode="cot", max_new_tokens=144, probe=False)
        _job(f"{pref}_batched_idx", mid, v3_eval, "batched_prefix", "explicit_tags", answer_mode="cot", max_new_tokens=144, probe=False)

    # === PART B: Study 5 Real-World 12-Task MUIRBENCH (N=240) across ALL 4 Open-Weight VLMs ===
    muir_models = [
        ("qwen3b_muir", "Qwen/Qwen2.5-VL-3B-Instruct", True, 8),
        ("qwen7b_muir", "Qwen/Qwen2.5-VL-7B-Instruct", True, 6),
        ("smolvlm2_muir", "HuggingFaceTB/SmolVLM2-2.2B-Instruct", True, 8),
        ("llava7b_muir", "llava-hf/llava-interleave-qwen-7b-hf", True, 6),
    ]
    for pref, mid, do_p, max_pi in muir_models:
        _job(f"{pref}_interleaved_idx", mid, muir_eval, "interleaved", "explicit_tags", answer_mode="mcq", max_new_tokens=96, probe=do_p, max_probe_images=max_pi)
        _job(f"{pref}_batched_idx", mid, muir_eval, "batched_prefix", "explicit_tags", answer_mode="mcq", max_new_tokens=96, probe=do_p, max_probe_images=max_pi)
        _job(f"{pref}_interleaved_none", mid, muir_eval, "interleaved", "none", answer_mode="mcq", max_new_tokens=96, probe=False)
        _job(f"{pref}_batched_none", mid, muir_eval, "batched_prefix", "none", answer_mode="mcq", max_new_tokens=96, probe=False)

    analyze_v4_v5(exp_root)
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Studies 4 & 5 cross-arch and real-world MUIRBENCH suite.")
    parser.add_argument("--exp-root", type=Path, required=True)
    parser.add_argument("--muir-per-task", type=int, default=20)
    parser.add_argument("--only-prepare-muir", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_v4_v5_suite(
        exp_root=args.exp_root,
        muir_per_task=args.muir_per_task,
        only_prepare_muir=args.only_prepare_muir,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
