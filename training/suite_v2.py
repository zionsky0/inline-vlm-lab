"""Study 2 (v2) Multi-Seed + Cross-Scale 7B Confirmation Suite & Pooled Analyzer.

Runs on Colab T4 (16 GB):
  1. Generates v2 no-ceiling 3-task dataset (`270` train, `240` counterbalanced-twin eval across N=3,5,7,9).
  2. Zero-shot Cross-Scale Check:
       - Qwen2.5-VL-3B-Instruct (`interleaved_idx`, `batched_idx`, `interleaved_none`, `batched_none`)
       - Qwen2.5-VL-7B-Instruct (`interleaved_idx`, `batched_idx`, `interleaved_none`, `batched_none`)
  3. 3-Seed Matched QLoRA Training (`seeds = 42, 43, 44`):
       - Model A (`interleaved` + `explicit_tags`) x 3 seeds
       - Model B (`batched_prefix` + `explicit_tags`) x 3 seeds
  4. In-layout & Cross-layout Transfer Evaluation across all 3 seeds (+ 36-layer eager probe on seed 42).
  5. Pooled multi-seed mean ± SD report, pooled paired McNemar p-values, and PNG figures.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from training.analyze import bootstrap_ci, exact_mcnemar_pvalue
from training.config import preset_for_arm
from training.dataset_v2 import generate_v2_curriculum
from training.train import is_arm_completed, run_training


def _fsync_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(data, indent=2) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _run_cmd(cmd: list[str]) -> None:
    print(f"\n[V2 EXEC] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def analyze_v2(exp_root: Path) -> Path:
    eval_dir = exp_root / "evals"
    jobs: dict[str, list[dict[str, Any]]] = {}
    if eval_dir.is_dir():
        for p in sorted(eval_dir.glob("*.jsonl")):
            rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if rows:
                jobs[p.stem] = rows

    report_path = exp_root / "v2_report.md"
    lines = [
        "# Study 2 (v2) — Multi-Seed No-Ceiling & 7B Cross-Scale Report",
        "",
        "## 1. Per-Job Results (`N = 240` Counterbalanced Clean Samples Each)",
        "",
        "| Eval Job | Accuracy (95% CI) | `svhn_arith` | `receipt_audit` | `visual_program` | N=3 | N=5 | OOD N=7 | OOD N=9 | Swap Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    pct = lambda xs: f"{sum(xs)/len(xs)*100:.1f}%" if xs else "—"

    for name, rows in jobs.items():
        accs = [1.0 if r.get("exact_match") else 0.0 for r in rows]
        swaps = [1.0 if r.get("attribute_swap") else 0.0 for r in rows]
        m, lo, hi = bootstrap_ci(accs)
        by_t: dict[str, list[float]] = defaultdict(list)
        by_n: dict[int, list[float]] = defaultdict(list)
        for r in rows:
            by_t[str(r.get("task_type"))].append(1.0 if r.get("exact_match") else 0.0)
            by_n[int(r["n_images"])].append(1.0 if r.get("exact_match") else 0.0)
        lines.append(
            f"| `{name}` | {m*100:.1f}% [{lo*100:.1f}%, {hi*100:.1f}%] | "
            f"{pct(by_t['svhn_arith'])} | {pct(by_t['receipt_audit'])} | {pct(by_t['visual_program'])} | "
            f"{pct(by_n[3])} | {pct(by_n[5])} | {pct(by_n[7])} | {pct(by_n[9])} | {pct(swaps)} |"
        )

    # Multi-seed mean ± SD aggregation across seeds
    seed_groups = {
        "Model A (Interleaved) → Interleaved": [k for k in jobs if k.startswith("model_a_s") and k.endswith("_in")],
        "Model A (Interleaved) → Batched Transfer": [k for k in jobs if k.startswith("model_a_s") and k.endswith("_xfer")],
        "Model B (Batched) → Batched": [k for k in jobs if k.startswith("model_b_s") and k.endswith("_in")],
        "Model B (Batched) → Interleaved Transfer": [k for k in jobs if k.startswith("model_b_s") and k.endswith("_xfer")],
    }
    if any(seed_groups.values()):
        lines += [
            "",
            "## 2. Multi-Seed Mean ± SD Summary (`Seeds = 42, 43, 44`)",
            "",
            "| Condition | Seeds | Overall (Mean ± SD) | `svhn_arith` | `receipt_audit` | `visual_program` | OOD N=9 |",
            "|---|---:|---:|---:|---:|---:|---:|",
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
                f"{_stat(lambda rs: sum(r['exact_match'] for r in rs if r['task_type']=='svhn_arith')/max(1,sum(1 for r in rs if r['task_type']=='svhn_arith')))} | "
                f"{_stat(lambda rs: sum(r['exact_match'] for r in rs if r['task_type']=='receipt_audit')/max(1,sum(1 for r in rs if r['task_type']=='receipt_audit')))} | "
                f"{_stat(lambda rs: sum(r['exact_match'] for r in rs if r['task_type']=='visual_program')/max(1,sum(1 for r in rs if r['task_type']=='visual_program')))} | "
                f"{_stat(lambda rs: sum(r['exact_match'] for r in rs if int(r['n_images'])==9)/max(1,sum(1 for r in rs if int(r['n_images'])==9)))} |"
            )

    # Paired McNemar tests (Zero-shot 3B, Zero-shot 7B, and Pooled 3-Seed 720-pair tests!)
    lines += [
        "",
        "## 3. Exact Two-Sided Paired McNemar Tests",
        "",
        "| Comparison | Paired N | A-only | B-only | Exact p-value |",
        "|---|---:|---:|---:|---:|",
    ]
    single_pairs = [
        ("base3b_interleaved_none", "base3b_batched_none"),
        ("base3b_interleaved_idx", "base3b_batched_idx"),
        ("base7b_interleaved_none", "base7b_batched_none"),
        ("base7b_interleaved_idx", "base7b_batched_idx"),
    ]
    for a, b in single_pairs:
        if a in jobs and b in jobs:
            ma = {r["sample_id"]: bool(r["exact_match"]) for r in jobs[a]}
            mb = {r["sample_id"]: bool(r["exact_match"]) for r in jobs[b]}
            ks = sorted(set(ma) & set(mb))
            ao = sum(1 for k in ks if ma[k] and not mb[k])
            bo = sum(1 for k in ks if mb[k] and not ma[k])
            lines.append(f"| `{a}` vs `{b}` | {len(ks)} | {ao} | {bo} | {exact_mcnemar_pvalue(ao, bo):.4g} |")

    # Pooled 3-seed paired comparisons
    for label, a_tpl, b_tpl in [
        ("Pooled 3-Seed In-Layout (`Model A` vs `Model B`)", "model_a_s{s}_in", "model_b_s{s}_in"),
        ("Pooled 3-Seed Cross-Transfer (`A→Batched` vs `B→Interleaved`)", "model_a_s{s}_xfer", "model_b_s{s}_xfer"),
        ("Pooled 3-Seed Both on Batched (`A→Batched` vs `B→Batched`)", "model_a_s{s}_xfer", "model_b_s{s}_in"),
    ]:
        ao_tot, bo_tot, n_tot = 0, 0, 0
        for s in (42, 43, 44):
            ak, bk = a_tpl.format(s=s), b_tpl.format(s=s)
            if ak in jobs and bk in jobs:
                ma = {r["sample_id"]: bool(r["exact_match"]) for r in jobs[ak]}
                mb = {r["sample_id"]: bool(r["exact_match"]) for r in jobs[bk]}
                ks = sorted(set(ma) & set(mb))
                n_tot += len(ks)
                ao_tot += sum(1 for k in ks if ma[k] and not mb[k])
                bo_tot += sum(1 for k in ks if mb[k] and not ma[k])
        if n_tot > 0:
            lines.append(f"| **{label}** | {n_tot} | {ao_tot} | {bo_tot} | **{exact_mcnemar_pvalue(ao_tot, bo_tot):.4g}** |")

    # Plots
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
        # Left: 3B vs 7B Zero-shot scaling
        for jn, lbl, ls, col in [
            ("base3b_batched_idx", "3B Base · Batched (tagged)", "--", "#f97316"),
            ("base3b_interleaved_idx", "3B Base · Interleaved (tagged)", "-", "#2563eb"),
            ("base7b_batched_idx", "7B Base · Batched (tagged)", "--", "#dc2626"),
            ("base7b_interleaved_idx", "7B Base · Interleaved (tagged)", "-", "#059669"),
        ]:
            if jn in jobs:
                bn: dict[int, list[float]] = defaultdict(list)
                for r in jobs[jn]:
                    bn[int(r["n_images"])].append(1.0 if r["exact_match"] else 0.0)
                xs = sorted(bn.keys())
                ax1.plot(xs, [sum(bn[x])/len(bn[x])*100 for x in xs], ls, marker="o", color=col, linewidth=2, label=lbl)
        ax1.set_title("Cross-Scale Zero-Shot (Qwen2.5-VL 3B vs. 7B)")
        ax1.set_xlabel("Images per Prompt (N)")
        ax1.set_ylabel("Exact-Match Accuracy (%)")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=8)

        # Right: 3-Seed Mean ± SD across N for Model A vs Model B
        for grp_lbl, keys, ls, col in [
            ("Model A (Interleaved, 3-seed mean)", seed_groups["Model A (Interleaved) → Interleaved"], "-", "#2563eb"),
            ("Model A → Batched Transfer (3-seed)", seed_groups["Model A (Interleaved) → Batched Transfer"], "--", "#60a5fa"),
            ("Model B (Batched, 3-seed mean)", seed_groups["Model B (Batched) → Batched"], "-", "#ea580c"),
            ("Model B → Interleaved Transfer (3-seed)", seed_groups["Model B (Batched) → Interleaved Transfer"], "--", "#fb923c"),
        ]:
            if not keys:
                continue
            ns = sorted({int(r["n_images"]) for r in jobs[keys[0]]})
            means, sds = [], []
            for n in ns:
                per_seed = [
                    sum(1.0 for r in jobs[k] if int(r["n_images"]) == n and r["exact_match"])
                    / max(1, sum(1 for r in jobs[k] if int(r["n_images"]) == n))
                    * 100.0
                    for k in keys
                ]
                means.append(statistics.mean(per_seed))
                sds.append(statistics.stdev(per_seed) if len(per_seed) > 1 else 0.0)
            ax2.errorbar(ns, means, yerr=sds, linestyle=ls, marker="o", color=col, linewidth=2, capsize=3, label=grp_lbl)
        ax2.axvspan(5.5, 9.3, color="#fef3c7", alpha=0.25, label="OOD Region (N=7, 9)")
        ax2.set_title("3-Seed QLoRA Scaling & Transfer (Mean ± SD)")
        ax2.set_xlabel("Images per Prompt (N)")
        ax2.set_ylabel("Exact-Match Accuracy (%)")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=7.5)

        fig.tight_layout()
        fig.savefig(exp_root / "v2_fig_multiseed_and_7b.png", dpi=180)
        plt.close(fig)
    except ImportError:
        pass

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[V2 REPORT WRITTEN] {report_path}")
    return report_path


def run_v2_suite(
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
        "study": "v2_no_ceiling_multiseed_7b",
        "exp_root": str(exp_root),
        "seeds": seeds,
        "include_7b": include_7b,
        "train_samples": 3 * 3 * train_per_bucket,
        "eval_samples": 3 * 4 * eval_base_per_bucket * 2,
        "epochs": epochs,
    }
    print(f"[V2 PLAN]\n{json.dumps(plan, indent=2)}", flush=True)
    if dry_run:
        return plan

    ds_done = ds_dir / "dataset.done"
    if not ds_done.is_file():
        generate_v2_curriculum(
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
        ]
        if adapter_dir is not None:
            cmd += ["--adapter-dir", str(adapter_dir)]
        if not probe:
            cmd.append("--no-probe")
        _run_cmd(cmd)
        _fsync_json(done_f, {"job_name": job_name})

    # 1. Zero-shot 3B baseline (with probe on idx arms, fast sdpa on unindexed arms)
    _eval_job("base3b_interleaved_idx", "Qwen/Qwen2.5-VL-3B-Instruct", "interleaved", "explicit_tags", probe=True)
    _eval_job("base3b_batched_idx", "Qwen/Qwen2.5-VL-3B-Instruct", "batched_prefix", "explicit_tags", probe=True)
    _eval_job("base3b_interleaved_none", "Qwen/Qwen2.5-VL-3B-Instruct", "interleaved", "none", probe=False)
    _eval_job("base3b_batched_none", "Qwen/Qwen2.5-VL-3B-Instruct", "batched_prefix", "none", probe=False)

    # 2. Cross-scale Zero-shot 7B check (4-bit NF4 + sdpa fast eval on T4 16 GB)
    if include_7b:
        _eval_job("base7b_interleaved_idx", "Qwen/Qwen2.5-VL-7B-Instruct", "interleaved", "explicit_tags", probe=False)
        _eval_job("base7b_batched_idx", "Qwen/Qwen2.5-VL-7B-Instruct", "batched_prefix", "explicit_tags", probe=False)
        _eval_job("base7b_interleaved_none", "Qwen/Qwen2.5-VL-7B-Instruct", "interleaved", "none", probe=False)
        _eval_job("base7b_batched_none", "Qwen/Qwen2.5-VL-7B-Instruct", "batched_prefix", "none", probe=False)

    # 3. 3-Seed Matched QLoRA Training & Evaluation (Model A vs Model B)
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
        probe_flag = (s == seeds[0])  # Full 36-layer probe on first seed, fast sdpa on seeds 2 & 3
        _eval_job(f"model_a_s{s}_in", "Qwen/Qwen2.5-VL-3B-Instruct", "interleaved", "explicit_tags", ad_a, probe=probe_flag)
        _eval_job(f"model_a_s{s}_xfer", "Qwen/Qwen2.5-VL-3B-Instruct", "batched_prefix", "explicit_tags", ad_a, probe=False)
        _eval_job(f"model_b_s{s}_in", "Qwen/Qwen2.5-VL-3B-Instruct", "batched_prefix", "explicit_tags", ad_b, probe=probe_flag)
        _eval_job(f"model_b_s{s}_xfer", "Qwen/Qwen2.5-VL-3B-Instruct", "interleaved", "explicit_tags", ad_b, probe=False)

    analyze_v2(exp_root)
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Study 2 multi-seed + 7B confirmation suite.")
    parser.add_argument("--exp-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--no-7b", action="store_true")
    parser.add_argument("--train-per-bucket", type=int, default=24)
    parser.add_argument("--eval-base-per-bucket", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_v2_suite(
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
