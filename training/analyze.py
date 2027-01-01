"""Statistical analysis, Markdown report, and publication-ready plots for inline-vlm-lab."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Two-sided exact McNemar binomial p-value for discordant pairs (b, c). Zero external deps."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def bootstrap_ci(values: Sequence[float], *, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    """Return `(mean, ci_low_95, ci_high_95)` via deterministic percentile bootstrap."""
    if not values:
        return 0.0, 0.0, 0.0
    n = len(values)
    mean_v = sum(values) / n
    if n == 1:
        return mean_v, mean_v, mean_v
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = sum(values[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return mean_v, lo, hi


def _load_eval_jobs(eval_dir: Path, *, include_permuted: bool = False) -> dict[str, list[dict[str, Any]]]:
    """Load eval logs.

    By default, rows with a non-null `permutation_seed` are dropped. Post-hoc slot shuffling in
    `compile_conversation` re-orders images without recomputing `expected_answer`, so those rows are
    graded against stale answer keys (see `runs/t4_massive_results/README.md`). Counterbalanced
    twins with recomputed answers (Study 2+) carry `permutation_seed = None` and are kept.
    """
    jobs: dict[str, list[dict[str, Any]]] = {}
    if not eval_dir.is_dir():
        return jobs
    for p in sorted(eval_dir.glob("*.jsonl")):
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not include_permuted:
            rows = [r for r in rows if r.get("permutation_seed") is None]
        if rows:
            jobs[p.stem] = rows
    return jobs


def _try_make_plots(jobs: dict[str, list[dict[str, Any]]], out_dir: Path) -> list[Path]:
    """Generate PNG charts if matplotlib is installed (preinstalled on Colab)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    created: list[Path] = []

    # Fig 1: Accuracy vs N (Scaling Cliff)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for job_name, rows in jobs.items():
        by_n: dict[int, list[float]] = defaultdict(list)
        for r in rows:
            by_n[int(r["n_images"])].append(1.0 if r.get("exact_match") else 0.0)
        xs = sorted(by_n.keys())
        ys = [sum(by_n[x]) / len(by_n[x]) * 100.0 for x in xs]
        ax.plot(xs, ys, marker="o", label=job_name)
    ax.set_title("Scaling Cliff: Exact-Match Accuracy vs. Number of Images (N)")
    ax.set_xlabel("Images per Prompt (N)")
    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.set_ylim(-5, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    p1 = out_dir / "fig1_scaling_cliff.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    created.append(p1)

    # Fig 2: Layer-wise Normalized Attention Entropy
    fig, ax = plt.subplots(figsize=(8, 4.8))
    plotted = False
    for job_name, rows in jobs.items():
        by_layer: dict[int, list[float]] = defaultdict(list)
        for r in rows:
            for lp in r.get("layer_profile") or []:
                by_layer[int(lp["layer"])].append(float(lp["entropy"]))
        if by_layer:
            xs = sorted(by_layer.keys())
            ys = [sum(by_layer[x]) / len(by_layer[x]) for x in xs]
            ax.plot(xs, ys, label=job_name)
            plotted = True
    if plotted:
        ax.set_title("Layer-wise Visual Attention Entropy (Lower = Sharper Binding)")
        ax.set_xlabel("Decoder Layer")
        ax.set_ylabel("Normalized Entropy (0=sharp, 1=uniform)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="best")
        fig.tight_layout()
        p2 = out_dir / "fig2_layer_entropy.png"
        fig.savefig(p2, dpi=160)
        created.append(p2)
    plt.close(fig)

    return created


def analyze_experiment(exp_root: Path) -> Path:
    eval_dir = exp_root / "evals"
    jobs = _load_eval_jobs(eval_dir)
    report_path = exp_root / "report.md"

    lines: list[str] = [
        f"# inline-vlm-lab Experiment Report (`{exp_root.name}`)",
        "",
        "## 1. Overall Results (Accuracy, 95% Bootstrap CI, Attribute-Swap Rate & Entropy)",
        "",
        "| Eval Job | Samples | Accuracy (95% CI) | Swap Rate | Mean Entropy |",
        "|---|---:|---:|---:|---:|",
    ]

    for job_name, rows in jobs.items():
        accs = [1.0 if r.get("exact_match") else 0.0 for r in rows]
        swaps = [1.0 if r.get("attribute_swap") else 0.0 for r in rows]
        ents = [float(r["mean_layer_entropy"]) for r in rows if r.get("mean_layer_entropy") is not None]
        m, lo, hi = bootstrap_ci(accs)
        sw = sum(swaps) / max(1, len(swaps))
        ent_str = f"{sum(ents) / len(ents):.4f}" if ents else "—"
        lines.append(
            f"| `{job_name}` | {len(rows)} | {m*100:.1f}% [{lo*100:.1f}%, {hi*100:.1f}%] | {sw*100:.1f}% | {ent_str} |"
        )

    # 2. Scaling Cliff by N
    all_ns = sorted({int(r["n_images"]) for rows in jobs.values() for r in rows})
    if all_ns:
        lines += ["", "## 2. Scaling Cliff (Accuracy % by Image Count $N$)", ""]
        header = "| Eval Job | " + " | ".join(f"N={n}" for n in all_ns) + " |"
        sep = "|---|" + "|".join("---:" for _ in all_ns) + "|"
        lines += [header, sep]
        for job_name, rows in jobs.items():
            by_n: dict[int, list[float]] = defaultdict(list)
            for r in rows:
                by_n[int(r["n_images"])].append(1.0 if r.get("exact_match") else 0.0)
            cells = [
                f"{(sum(by_n[n]) / len(by_n[n]) * 100):.1f}%" if by_n[n] else "—"
                for n in all_ns
            ]
            lines.append(f"| `{job_name}` | " + " | ".join(cells) + " |")

    # 3. Breakdown by Task Type
    all_tasks = sorted({str(r.get("task_type", "unknown")) for rows in jobs.values() for r in rows})
    if all_tasks:
        lines += ["", "## 3. Accuracy & Swap Rate by Task Type", ""]
        header = "| Eval Job | " + " | ".join(all_tasks) + " |"
        sep = "|---|" + "|".join("---:" for _ in all_tasks) + "|"
        lines += [header, sep]
        for job_name, rows in jobs.items():
            by_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                by_t[str(r.get("task_type", "unknown"))].append(r)
            cells = []
            for t in all_tasks:
                tr = by_t[t]
                if not tr:
                    cells.append("—")
                else:
                    acc = sum(1 for x in tr if x.get("exact_match")) / len(tr) * 100.0
                    sw = sum(1 for x in tr if x.get("attribute_swap")) / len(tr) * 100.0
                    cells.append(f"{acc:.1f}% (sw {sw:.0f}%)")
            lines.append(f"| `{job_name}` | " + " | ".join(cells) + " |")

    # 4. Paired McNemar Tests
    key_pairs = [
        ("model_a_on_interleaved_idx", "model_b_on_batched_idx"),
        ("model_a_on_interleaved", "model_b_on_batched"),
        ("model_c_on_interleaved_none", "model_b_on_batched_idx"),
        ("model_a_on_interleaved_idx", "model_c_on_interleaved_idx"),
        ("model_a_transfer_batched_idx", "model_b_transfer_interleaved_idx"),
        ("base_interleaved_idx", "base_batched_idx"),
        ("base_interleaved_none", "base_batched_none"),
        ("model_a_on_interleaved_idx", "base_interleaved_idx"),
        ("model_b_on_batched_idx", "base_batched_idx"),
    ]
    paired_lines = []
    for a_name, b_name in key_pairs:
        if a_name not in jobs or b_name not in jobs:
            continue
        map_a = {(r["sample_id"], r.get("permutation_seed")): bool(r.get("exact_match")) for r in jobs[a_name]}
        map_b = {(r["sample_id"], r.get("permutation_seed")): bool(r.get("exact_match")) for r in jobs[b_name]}
        common = sorted(set(map_a) & set(map_b), key=lambda k: (str(k[0]), -1 if k[1] is None else int(k[1])))
        if not common:
            continue
        a_only = sum(1 for k in common if map_a[k] and not map_b[k])
        b_only = sum(1 for k in common if map_b[k] and not map_a[k])
        pval = exact_mcnemar_pvalue(a_only, b_only)
        paired_lines.append(
            f"| `{a_name}` vs `{b_name}` | {len(common)} | {a_only} | {b_only} | {pval:.4g} |"
        )

    if paired_lines:
        lines += [
            "",
            "## 4. Paired Statistical Tests (Exact Two-Sided McNemar)",
            "",
            "| Comparison | Paired N | A-only Correct | B-only Correct | p-value |",
            "|---|---:|---:|---:|---:|",
            *paired_lines,
        ]

    plots = _try_make_plots(jobs, exp_root)
    if plots:
        lines += ["", "## 5. Generated Figures", ""]
        for p in plots:
            lines.append(f"- `{p.name}`")

    text = "\n".join(lines) + "\n"
    with report_path.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())

    print(f"[REPORT WRITTEN] {report_path} ({len(jobs)} eval jobs, {len(plots)} figures)")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze inline-vlm-lab eval JSONLs and generate report.")
    parser.add_argument("--exp-root", type=Path, required=True)
    args = parser.parse_args()
    analyze_experiment(args.exp_root)


if __name__ == "__main__":
    main()
