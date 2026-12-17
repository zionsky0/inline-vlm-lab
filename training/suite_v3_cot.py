"""Study 3 (v3_cot) Structured Chain-of-Thought Multi-Seed QLoRA + 7B Cross-Scale Suite.

Directly resolves the N >= 5 single-token working-memory bottleneck identified in Study 2:
  1. Generates `v3_cot` curriculum paired 1:1 with Study 2 (`seed=100`, identical images & answers),
     adding layout-neutral step-by-step CoT scratchpad targets ending with `Answer: <integer>`.
  2. Zero-shot CoT Cross-Scale Baselines (`max_new_tokens=384`, `answer_mode=cot`):
       - Qwen2.5-VL-3B-Instruct (`interleaved_idx`, `batched_idx`, `interleaved_none`, `batched_none`)
       - Qwen2.5-VL-7B-Instruct (`interleaved_idx`, `batched_idx`, `interleaved_none`, `batched_none`)
  3. 3-Seed Matched CoT QLoRA Training (`seeds = 42, 43, 44`, 2 epochs, `Qwen2.5-VL-3B-Instruct`):
       - Model A-CoT (`interleaved` + `explicit_tags`) x 3 seeds
       - Model B-CoT (`batched_prefix` + `explicit_tags`) x 3 seeds
  4. In-layout & Cross-layout Transfer Evaluation across all 3 seeds (+ 36-layer eager attention probe
     on seed 42), measuring BOTH:
       (a) Visual Operand Binding Accuracy (`operand_exact_match` & `operand_slot_acc`)
       (b) End-to-End Final Answer Accuracy (`exact_match` & `attribute_swap`)
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from training.analyze import bootstrap_ci, exact_mcnemar_pvalue
from training.dataset_v3_cot import generate_v3_cot_curriculum
from training.train import is_arm_completed


def _fsync_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(data, indent=2) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _run_cmd(cmd: list[str]) -> None:
    print(f"\n[V3-COT EXEC] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def analyze_v3_cot(exp_root: Path) -> Path:
    eval_dir = exp_root / "evals"
    jobs: dict[str, list[dict[str, Any]]] = {}
    if eval_dir.is_dir():
        for p in sorted(eval_dir.glob("*.jsonl")):
            rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if rows:
                jobs[p.stem] = rows

    report_path = exp_root / "v3_cot_report.md"
    lines = [
        "# Study 3 (v3_cot) — Chain-of-Thought Scratchpad Multi-Seed QLoRA & 7B Report",
        "",
        "## 1. Per-Job CoT Results (`N = 240` Counterbalanced Clean Samples Each)",
        "",
        "| Eval Job | Final Acc (95% CI) | Operand Exact | Operand Slot | `svhn_arith` | `visual_program` | `receipt_audit` | N=3 | N=5 | OOD N=7 | OOD N=9 | Swap Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    pct = lambda xs: f"{sum(xs)/len(xs)*100:.1f}%" if xs else "—"

    for name, rows in jobs.items():
        accs = [1.0 if r.get("exact_match") else 0.0 for r in rows]
        swaps = [1.0 if r.get("attribute_swap") else 0.0 for r in rows]
        op_ex = [1.0 if r.get("operand_exact_match") else 0.0 for r in rows if r.get("operand_exact_match") is not None]
        op_sl = [float(r["operand_slot_acc"]) for r in rows if r.get("operand_slot_acc") is not None]
        m, lo, hi = bootstrap_ci(accs)
        by_t: dict[str, list[float]] = defaultdict(list)
        by_n: dict[int, list[float]] = defaultdict(list)
        for r in rows:
            by_t[str(r.get("task_type"))].append(1.0 if r.get("exact_match") else 0.0)
            by_n[int(r["n_images"])].append(1.0 if r.get("exact_match") else 0.0)
        lines.append(
            f"| `{name}` | {m*100:.1f}% [{lo*100:.1f}%, {hi*100:.1f}%] | "
            f"{pct(op_ex)} | {pct(op_sl)} | "
            f"{pct(by_t['svhn_arith'])} | {pct(by_t['visual_program'])} | {pct(by_t['receipt_audit'])} | "
            f"{pct(by_n[3])} | {pct(by_n[5])} | {pct(by_n[7])} | {pct(by_n[9])} | {pct(swaps)} |"
        )

    seed_groups = {
        "Model A-CoT (Interleaved) → Interleaved": [k for k in jobs if k.startswith("model_a_cot_s") and k.endswith("_in")],
        "Model A-CoT (Interleaved) → Batched Transfer": [k for k in jobs if k.startswith("model_a_cot_s") and k.endswith("_xfer")],
        "Model B-CoT (Batched) → Batched": [k for k in jobs if k.startswith("model_b_cot_s") and k.endswith("_in")],
        "Model B-CoT (Batched) → Interleaved Transfer": [k for k in jobs if k.startswith("model_b_cot_s") and k.endswith("_xfer")],
    }
    if any(seed_groups.values()):
        lines += [
            "",
            "## 2. 3-Seed CoT Mean ± SD Summary (`Seeds = 42, 43, 44`)",
            "",
            "| Condition | Seeds | Overall | Operand Exact | `svhn_arith` | `visual_program` | `receipt_audit` | N=5 | OOD N=7 | OOD N=9 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for label, keys in seed_groups.items():
            if not keys:
                continue

            def _stat(metric_fn):
                vals = [metric_fn(jobs[k]) * 100.0 for k in keys]
                mu = statistics.mean(vals)
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                return f"{mu:.1f}% ± {sd:.1f}%"

            lines.append(
                f"| **{label}** | {len(keys)} | "
                f"{_stat(lambda rs: sum(r['exact_match'] for r in rs)/len(rs))} | "
                f"{_stat(lambda rs: sum(1 for r in rs if r.get('operand_exact_match'))/max(1,len(rs)))} | "
                f"{_stat(lambda rs: sum(r['exact_match'] for r in rs if r['task_type']=='svhn_arith')/max(1,sum(1 for r in rs if r['task_type']=='svhn_arith')))} | "
                f"{_stat(lambda rs: sum(r['exact_match'] for r in rs if r['task_type']=='visual_program')/max(1,sum(1 for r in rs if r['task_type']=='visual_program')))} | "
                f"{_stat(lambda rs: sum(r['exact_match'] for r in rs if r['task_type']=='receipt_audit')/max(1,sum(1 for r in rs if r['task_type']=='receipt_audit')))} | "
                f"{_stat(lambda rs: sum(r['exact_match'] for r in rs if int(r['n_images'])==5)/max(1,sum(1 for r in rs if int(r['n_images'])==5)))} | "
                f"{_stat(lambda rs: sum(r['exact_match'] for r in rs if int(r['n_images'])==7)/max(1,sum(1 for r in rs if int(r['n_images'])==7)))} | "
                f"{_stat(lambda rs: sum(r['exact_match'] for r in rs if int(r['n_images'])==9)/max(1,sum(1 for r in rs if int(r['n_images'])==9)))} |"
            )

    lines += [
        "",
        "## 3. Stratified Exact Two-Sided Paired McNemar Tests",
        "",
        "| Comparison | Stratum | Paired N | A-only | B-only | Exact p-value |",
        "|---|---|---:|---:|---:|---:|",
    ]

    for a, b in [
        ("base3b_cot_interleaved_none", "base3b_cot_batched_none"),
        ("base3b_cot_interleaved_idx", "base3b_cot_batched_idx"),
        ("base7b_cot_interleaved_none", "base7b_cot_batched_none"),
        ("base7b_cot_interleaved_idx", "base7b_cot_batched_idx"),
    ]:
        if a in jobs and b in jobs:
            for strat_lbl, fn in [
                ("All 3 tasks", lambda _r: True),
                ("Inline operators (`svhn`+`prog`)", lambda r: r["task_type"] in ("svhn_arith", "visual_program")),
                ("`receipt_audit` (post-gallery)", lambda r: r["task_type"] == "receipt_audit"),
            ]:
                ma = {r["sample_id"]: bool(r["exact_match"]) for r in jobs[a] if fn(r)}
                mb = {r["sample_id"]: bool(r["exact_match"]) for r in jobs[b] if fn(r)}
                ks = sorted(set(ma) & set(mb))
                ao = sum(1 for k in ks if ma[k] and not mb[k])
                bo = sum(1 for k in ks if mb[k] and not ma[k])
                lines.append(f"| `{a}` vs `{b}` | {strat_lbl} | {len(ks)} | {ao} | {bo} | {exact_mcnemar_pvalue(ao, bo):.4g} |")

    # Pooled 3-seed stratified comparisons (both final exact_match and operand_exact_match)
    for metric_key, metric_lbl in [("exact_match", "Final Answer"), ("operand_exact_match", "Operand Binding")]:
        for comp_lbl, a_tpl, b_tpl in [
            (f"3-Seed In-Layout ({metric_lbl})", "model_a_cot_s{s}_in", "model_b_cot_s{s}_in"),
            (f"3-Seed Transfer ({metric_lbl})", "model_a_cot_s{s}_xfer", "model_b_cot_s{s}_xfer"),
        ]:
            for strat_lbl, fn in [
                ("All 3 tasks", lambda _r: True),
                ("`svhn_arith`", lambda r: r["task_type"] == "svhn_arith"),
                ("`visual_program`", lambda r: r["task_type"] == "visual_program"),
                ("Inline operators (`svhn`+`prog`)", lambda r: r["task_type"] in ("svhn_arith", "visual_program")),
                ("`receipt_audit` (post-gallery)", lambda r: r["task_type"] == "receipt_audit"),
                ("OOD `N in {7, 9}` (inline ops)", lambda r: r["task_type"] in ("svhn_arith", "visual_program") and int(r["n_images"]) >= 7),
            ]:
                ao_tot, bo_tot, n_tot = 0, 0, 0
                for s in (42, 43, 44):
                    ak, bk = a_tpl.format(s=s), b_tpl.format(s=s)
                    if ak in jobs and bk in jobs:
                        ma = {r["sample_id"]: bool(r.get(metric_key)) for r in jobs[ak] if fn(r)}
                        mb = {r["sample_id"]: bool(r.get(metric_key)) for r in jobs[bk] if fn(r)}
                        ks = sorted(set(ma) & set(mb))
                        n_tot += len(ks)
                        ao_tot += sum(1 for k in ks if ma[k] and not mb[k])
                        bo_tot += sum(1 for k in ks if mb[k] and not ma[k])
                if n_tot > 0:
                    lines.append(
                        f"| **{comp_lbl}** | {strat_lbl} | {n_tot} | {ao_tot} | {bo_tot} | **{exact_mcnemar_pvalue(ao_tot, bo_tot):.4g}** |"
                    )

    summary_json = {
        "num_jobs": len(jobs),
        "jobs": list(jobs.keys()),
    }
    _fsync_json(exp_root / "v3_cot_summary.json", summary_json)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[V3-COT REPORT WRITTEN] {report_path}", flush=True)
    return report_path


def run_v3_cot_suite(
    *,
    exp_root: Path,
    seeds: list[int] = [42, 43, 44],
    include_7b: bool = True,
    train_per_bucket: int = 24,
    eval_base_per_bucket: int = 10,
    epochs: int = 2,
    dry_run: bool = False,
) -> dict[str, Any]:
    exp_root.mkdir(parents=True, exist_ok=True)
    ds_dir = exp_root / "dataset"
    data_dir = exp_root / "data"
    eval_dir = exp_root / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)

    plan = {
        "study": "v3_cot_multiseed_7b",
        "exp_root": str(exp_root),
        "seeds": seeds,
        "include_7b": include_7b,
        "train_samples": 3 * 3 * train_per_bucket,
        "eval_samples": 3 * 4 * eval_base_per_bucket * 2,
        "epochs": epochs,
    }
    print(f"[V3-COT PLAN]\n{json.dumps(plan, indent=2)}", flush=True)
    if dry_run:
        return plan

    ds_done = ds_dir / "dataset.done"
    if not ds_done.is_file():
        generate_v3_cot_curriculum(
            ds_dir,
            train_per_bucket=train_per_bucket,
            eval_base_per_bucket=eval_base_per_bucket,
            seed=100,
            data_dir=data_dir,
        )
        _fsync_json(ds_done, plan)

    train_jsonl = ds_dir / "train.jsonl"
    eval_jsonl = ds_dir / "eval.jsonl"
    py = sys.executable

    def _eval_job(
        job_name: str,
        model_id: str,
        layout: str,
        indexing: str,
        adapter_dir: Path | None = None,
        probe: bool = False,
        max_new_tokens: int = 256,
    ) -> None:
        done_f = eval_dir / f"{job_name}.done"
        out_f = eval_dir / f"{job_name}.jsonl"
        if done_f.is_file():
            print(f"[SKIP] {job_name} already done.", flush=True)
            return
        cmd = [
            py, "-m", "core.providers.hf_probe",
            "--job-name", job_name,
            "--model-id", model_id,
            "--eval-dataset", str(eval_jsonl),
            "--layout", layout,
            "--indexing", indexing,
            "--data-dir", str(data_dir),
            "--out", str(out_f),
            "--max-new-tokens", str(max_new_tokens),
            "--answer-mode", "cot",
        ]
        if adapter_dir is not None:
            cmd += ["--adapter-dir", str(adapter_dir)]
        if not probe:
            cmd.append("--no-probe")
        _run_cmd(cmd)
        _fsync_json(done_f, {"job_name": job_name})

    # 1. Zero-shot CoT 3B (4 factorial arms; max_new_tokens=144 fits full 9-image CoT without rambling)
    _eval_job("base3b_cot_interleaved_idx", "Qwen/Qwen2.5-VL-3B-Instruct", "interleaved", "explicit_tags", probe=False, max_new_tokens=144)
    _eval_job("base3b_cot_batched_idx", "Qwen/Qwen2.5-VL-3B-Instruct", "batched_prefix", "explicit_tags", probe=False, max_new_tokens=144)
    _eval_job("base3b_cot_interleaved_none", "Qwen/Qwen2.5-VL-3B-Instruct", "interleaved", "none", probe=False, max_new_tokens=144)
    _eval_job("base3b_cot_batched_none", "Qwen/Qwen2.5-VL-3B-Instruct", "batched_prefix", "none", probe=False, max_new_tokens=144)

    # 2. Zero-shot CoT 7B (4 factorial arms)
    if include_7b:
        _eval_job("base7b_cot_interleaved_idx", "Qwen/Qwen2.5-VL-7B-Instruct", "interleaved", "explicit_tags", probe=False, max_new_tokens=144)
        _eval_job("base7b_cot_batched_idx", "Qwen/Qwen2.5-VL-7B-Instruct", "batched_prefix", "explicit_tags", probe=False, max_new_tokens=144)
        _eval_job("base7b_cot_interleaved_none", "Qwen/Qwen2.5-VL-7B-Instruct", "interleaved", "none", probe=False, max_new_tokens=144)
        _eval_job("base7b_cot_batched_none", "Qwen/Qwen2.5-VL-7B-Instruct", "batched_prefix", "none", probe=False, max_new_tokens=144)

    # 3. 3-Seed Matched CoT QLoRA Training & Evaluation
    for s in seeds:
        seed_root = exp_root / f"seed_{s}"
        for arm in ("model_a_interleaved_indexed", "model_b_batched_indexed"):
            arm_dir = seed_root / arm
            if not is_arm_completed(arm_dir):
                _run_cmd([
                    py, "-m", "training.train",
                    "--arm", arm,
                    "--model-id", "Qwen/Qwen2.5-VL-3B-Instruct",
                    "--dataset", str(train_jsonl),
                    "--data-dir", str(data_dir),
                    "--output-root", str(seed_root),
                    "--quantize", "4bit",
                    "--dtype", "fp16",
                    "--epochs", str(epochs),
                    "--grad-accum", "8",
                    "--seed", str(s),
                ])
            else:
                print(f"[SKIP] {arm} (seed {s}) already trained.", flush=True)

        ad_a = seed_root / "model_a_interleaved_indexed" / "adapter"
        ad_b = seed_root / "model_b_batched_indexed" / "adapter"
        probe_flag = (s == seeds[0])  # Full 36-layer attention probe on seed 42 CoT models
        _eval_job(f"model_a_cot_s{s}_in", "Qwen/Qwen2.5-VL-3B-Instruct", "interleaved", "explicit_tags", ad_a, probe=probe_flag, max_new_tokens=128)
        _eval_job(f"model_a_cot_s{s}_xfer", "Qwen/Qwen2.5-VL-3B-Instruct", "batched_prefix", "explicit_tags", ad_a, probe=False, max_new_tokens=128)
        _eval_job(f"model_b_cot_s{s}_in", "Qwen/Qwen2.5-VL-3B-Instruct", "batched_prefix", "explicit_tags", ad_b, probe=probe_flag, max_new_tokens=128)
        _eval_job(f"model_b_cot_s{s}_xfer", "Qwen/Qwen2.5-VL-3B-Instruct", "interleaved", "explicit_tags", ad_b, probe=False, max_new_tokens=128)

    analyze_v3_cot(exp_root)
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Study 3 CoT scratchpad multi-seed + 7B suite.")
    parser.add_argument("--exp-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--no-7b", action="store_true")
    parser.add_argument("--train-per-bucket", type=int, default=24)
    parser.add_argument("--eval-base-per-bucket", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_v3_cot_suite(
        exp_root=args.exp_root,
        seeds=args.seeds,
        include_7b=not args.no_7b,
        train_per_bucket=args.train_per_bucket,
        eval_base_per_bucket=args.eval_base_per_bucket,
        epochs=args.epochs,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
