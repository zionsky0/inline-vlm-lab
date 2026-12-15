"""Deep mechanistic & clean-split analysis of Study 1 (36-layer attention profiles, seed=None)."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from training.analyze import bootstrap_ci, exact_mcnemar_pvalue


def load_clean_study1(eval_dir: Path) -> dict[str, list[dict[str, Any]]]:
    jobs: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(eval_dir.glob("*.jsonl")):
        rows = [
            json.loads(ln)
            for ln in p.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        clean = [r for r in rows if r.get("permutation_seed") is None]
        if clean:
            jobs[p.stem] = clean
    return jobs


def compute_mechanistic_insights(jobs: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Extract layer-wise entropy deltas, band summaries (early/mid/late), and error correlations."""
    layer_entropy: dict[str, dict[int, list[float]]] = {}
    layer_vis_mass: dict[str, dict[int, list[float]]] = {}
    correct_vs_wrong_ent: dict[str, dict[str, float | None]] = {}
    correct_vs_wrong_counts: dict[str, dict[str, int]] = {}

    for job_name, rows in jobs.items():
        le: dict[int, list[float]] = defaultdict(list)
        lm: dict[int, list[float]] = defaultdict(list)
        cw: dict[str, list[float]] = {"correct": [], "wrong": [], "swap": []}
        for r in rows:
            prof = r.get("layer_profile") or []
            if not prof:
                continue
            # Late-middle binding band (layers 18..31 on 36-layer Qwen2.5-VL-3B)
            mid_late = [float(x["entropy"]) for x in prof if 18 <= int(x["layer"]) <= 31]
            band_ent = sum(mid_late) / len(mid_late) if mid_late else float(r["mean_layer_entropy"])
            if r.get("exact_match"):
                cw["correct"].append(band_ent)
            else:
                cw["wrong"].append(band_ent)
                if r.get("attribute_swap"):
                    cw["swap"].append(band_ent)
            for item in prof:
                li = int(item["layer"])
                le[li].append(float(item["entropy"]))
                lm[li].append(float(item["visual_mass"]))
        layer_entropy[job_name] = {k: sum(v) / len(v) for k, v in sorted(le.items())}
        layer_vis_mass[job_name] = {k: sum(v) / len(v) for k, v in sorted(lm.items())}
        correct_vs_wrong_ent[job_name] = {
            k: round(sum(v) / len(v), 5) if v else None for k, v in cw.items()
        }
        correct_vs_wrong_counts[job_name] = {k: len(v) for k, v in cw.items()}

    # Find top divergence layers between base_batched_idx and base_interleaved_idx
    top_base_delta_layers: list[tuple[int, float]] = []
    if "base_batched_idx" in layer_entropy and "base_interleaved_idx" in layer_entropy:
        b_map = layer_entropy["base_batched_idx"]
        i_map = layer_entropy["base_interleaved_idx"]
        deltas = [(li, round(b_map[li] - i_map[li], 5)) for li in sorted(set(b_map) & set(i_map))]
        top_base_delta_layers = sorted(deltas, key=lambda x: x[1], reverse=True)[:8]

    # Top divergence layers between model_b_on_batched_idx and model_a_on_interleaved_idx
    top_trained_delta_layers: list[tuple[int, float]] = []
    if "model_b_on_batched_idx" in layer_entropy and "model_a_on_interleaved_idx" in layer_entropy:
        b_map = layer_entropy["model_b_on_batched_idx"]
        i_map = layer_entropy["model_a_on_interleaved_idx"]
        deltas = [(li, round(b_map[li] - i_map[li], 5)) for li in sorted(set(b_map) & set(i_map))]
        top_trained_delta_layers = sorted(deltas, key=lambda x: x[1], reverse=True)[:8]

    return {
        "layer_entropy": layer_entropy,
        "layer_vis_mass": layer_vis_mass,
        "correct_vs_wrong_midlate_entropy": correct_vs_wrong_ent,
        "correct_vs_wrong_counts": correct_vs_wrong_counts,
        "top_base_delta_layers": top_base_delta_layers,
        "top_trained_delta_layers": top_trained_delta_layers,
    }


def render_clean_study1_report(exp_root: Path) -> Path:
    eval_dir = exp_root / "evals"
    jobs = load_clean_study1(eval_dir)
    mech = compute_mechanistic_insights(jobs)

    # Generate clean mechanistic plots
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Plot 1: Clean seed=None Scaling Cliff
        fig, ax = plt.subplots(figsize=(8.2, 4.8))
        focus_jobs = [
            ("base_batched_none", "Base · Batched (no tags)", "--", "#94a3b8"),
            ("base_batched_idx", "Base · Batched (tagged)", "--", "#f97316"),
            ("base_interleaved_idx", "Base · Interleaved (tagged)", "--", "#38bdf8"),
            ("model_b_on_batched_idx", "Model B (Batched-LoRA) · Batched", "-", "#ea580c"),
            ("model_c_on_interleaved_none", "Model C (Interleaved-LoRA, no tags)", "-", "#10b981"),
            ("model_a_on_interleaved_idx", "Model A (Interleaved-LoRA) · Interleaved", "-", "#2563eb"),
        ]
        for jname, label, ls, color in focus_jobs:
            if jname not in jobs:
                continue
            by_n: dict[int, list[float]] = defaultdict(list)
            for r in jobs[jname]:
                by_n[int(r["n_images"])].append(1.0 if r.get("exact_match") else 0.0)
            xs = sorted(by_n.keys())
            ys = [sum(by_n[x]) / len(by_n[x]) * 100.0 for x in xs]
            ax.plot(xs, ys, linestyle=ls, marker="o", color=color, linewidth=2.0, label=label)
        ax.axvspan(6.5, 10.3, color="#fef3c7", alpha=0.25, label="OOD Region (N=8, 10)")
        ax.set_title("Study 1 (Clean Split, N=190): Scaling & OOD Generalization")
        ax.set_xlabel("Number of Images in Prompt (N)")
        ax.set_ylabel("Exact-Match Accuracy (%)")
        ax.set_ylim(0, 88)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")
        fig.tight_layout()
        fig.savefig(exp_root / "clean_fig1_scaling.png", dpi=180)
        plt.close(fig)

        # Plot 2: 36-Layer Entropy Delta (Batched - Interleaved)
        le = mech["layer_entropy"]
        if "base_batched_idx" in le and "base_interleaved_idx" in le:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
            layers = sorted(le["base_batched_idx"].keys())
            ax1.plot(layers, [le["base_batched_idx"][l] for l in layers], label="Base Batched (tagged)", color="#ea580c")
            ax1.plot(layers, [le["base_interleaved_idx"][l] for l in layers], label="Base Interleaved (tagged)", color="#2563eb")
            if "model_a_on_interleaved_idx" in le and "model_b_on_batched_idx" in le:
                ax1.plot(layers, [le["model_b_on_batched_idx"][l] for l in layers], "--", label="Model B Batched", color="#fb923c")
                ax1.plot(layers, [le["model_a_on_interleaved_idx"][l] for l in layers], "--", label="Model A Interleaved", color="#60a5fa")
            ax1.set_title("36-Layer Visual Attention Entropy Profile")
            ax1.set_xlabel("Qwen2.5-VL-3B Decoder Layer (0–35)")
            ax1.set_ylabel("Normalized Visual Entropy")
            ax1.grid(True, alpha=0.3)
            ax1.legend(fontsize=7.5)

            base_diff = [le["base_batched_idx"][l] - le["base_interleaved_idx"][l] for l in layers]
            ax2.bar(layers, base_diff, color=["#2563eb" if d > 0 else "#94a3b8" for d in base_diff], alpha=0.85)
            ax2.axhline(0, color="black", linewidth=0.8)
            ax2.set_title("Entropy Reduction from Interleaving (Batched − Interleaved)")
            ax2.set_xlabel("Decoder Layer (Positive = Sharper Interleaved Binding)")
            ax2.set_ylabel("Δ Normalized Entropy")
            ax2.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(exp_root / "clean_fig2_mechanistic_layers.png", dpi=180)
            plt.close(fig)
    except ImportError:
        pass

    out_md = exp_root / "clean_study1_report.md"
    lines = [
        "# Study 1 — Clean Unpermuted Split & 36-Layer Mechanistic Report (`N=190` / job)",
        "",
        "## 1. Clean Accuracy & Attention Entropy (`permutation_seed=None`)",
        "",
        "| Eval Job | Accuracy (95% CI) | `arith_chain` | `attr_swap` | `key_value` | `visual_diff` | OOD N=8 | OOD N=10 | Mean Entropy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, rows in jobs.items():
        accs = [1.0 if r["exact_match"] else 0.0 for r in rows]
        m, lo, hi = bootstrap_ci(accs)
        by_t: dict[str, list[float]] = defaultdict(list)
        by_n: dict[int, list[float]] = defaultdict(list)
        ents = [float(r["mean_layer_entropy"]) for r in rows if r.get("mean_layer_entropy") is not None]
        for r in rows:
            by_t[r["task_type"]].append(1.0 if r["exact_match"] else 0.0)
            by_n[int(r["n_images"])].append(1.0 if r["exact_match"] else 0.0)
        pct = lambda xs: f"{sum(xs)/len(xs)*100:.1f}%" if xs else "—"
        ent_s = f"{sum(ents)/len(ents):.4f}" if ents else "—"
        lines.append(
            f"| `{name}` | {m*100:.1f}% [{lo*100:.1f}%, {hi*100:.1f}%] | "
            f"{pct(by_t['arith_chain'])} | {pct(by_t['attr_swap'])} | {pct(by_t['key_value_lookup'])} | "
            f"{pct(by_t['visual_diff'])} | {pct(by_n[8])} | {pct(by_n[10])} | {ent_s} |"
        )

    lines += [
        "",
        "## 2. Mechanistic Findings Across 36 Decoder Layers",
        "",
        "### Top 8 Binding Layers (Largest Entropy Drop: `base_batched_idx` − `base_interleaved_idx`)",
        "",
        "| Layer | Base Batched Entropy | Base Interleaved Entropy | Δ Entropy (Batched − Interleaved) |",
        "|---:|---:|---:|---:|",
    ]
    le = mech["layer_entropy"]
    for li, delta in mech["top_base_delta_layers"]:
        lines.append(
            f"| Layer {li} | {le['base_batched_idx'][li]:.4f} | {le['base_interleaved_idx'][li]:.4f} | **+{delta:.4f}** |"
        )

    lines += [
        "",
        "### Mid-to-Late Layer (18–31) Entropy by Prediction Outcome",
        "",
        "| Eval Job | Correct Predictions | Wrong Predictions | Attribute-Swap Errors |",
        "|---|---:|---:|---:|",
    ]
    cw_counts = mech["correct_vs_wrong_counts"]

    def _fmt_ent(val: float | None, count: int) -> str:
        return f"{val:.4f} (n={count})" if val is not None and count > 0 else "— (n=0)"

    for name, cw in mech["correct_vs_wrong_midlate_entropy"].items():
        cnt = cw_counts[name]
        lines.append(
            f"| `{name}` | {_fmt_ent(cw['correct'], cnt['correct'])} | "
            f"{_fmt_ent(cw['wrong'], cnt['wrong'])} | {_fmt_ent(cw['swap'], cnt['swap'])} |"
        )

    # Task-specific paired McNemar on non-saturated compositional subset (arith_chain + visual_diff, N=100)
    lines += [
        "",
        "## 3. Clean Paired McNemar Tests (Overall N=190 & Non-Saturated Compositional Subset N=100)",
        "",
        "| Comparison | Subset | Paired N | A-only | B-only | Exact p-value |",
        "|---|---|---:|---:|---:|---:|",
    ]
    pairs = [
        ("base_interleaved_none", "base_batched_none"),
        ("base_interleaved_idx", "base_batched_idx"),
        ("model_a_on_interleaved_idx", "model_b_on_batched_idx"),
        ("model_a_transfer_batched_idx", "model_b_transfer_interleaved_idx"),
        ("model_c_on_interleaved_none", "model_b_on_batched_idx"),
    ]
    for a_name, b_name in pairs:
        if a_name not in jobs or b_name not in jobs:
            continue
        for subset_label, filter_fn in [
            ("All 4 tasks", lambda _r: True),
            ("Compositional (`arith` + `diff`)", lambda r: r["task_type"] in ("arith_chain", "visual_diff")),
            ("`arith_chain` only", lambda r: r["task_type"] == "arith_chain"),
        ]:
            ma = {r["sample_id"]: bool(r["exact_match"]) for r in jobs[a_name] if filter_fn(r)}
            mb = {r["sample_id"]: bool(r["exact_match"]) for r in jobs[b_name] if filter_fn(r)}
            common = sorted(set(ma) & set(mb))
            ao = sum(1 for k in common if ma[k] and not mb[k])
            bo = sum(1 for k in common if mb[k] and not ma[k])
            pv = exact_mcnemar_pvalue(ao, bo)
            lines.append(f"| `{a_name}` vs `{b_name}` | {subset_label} | {len(common)} | {ao} | {bo} | {pv:.4g} |")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (exp_root / "mechanistic_summary.json").write_text(json.dumps(mech, indent=2), encoding="utf-8")
    print(f"[CLEAN MECHANISTIC REPORT WRITTEN] {out_md}")
    return out_md


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-root", type=Path, default=Path("runs/t4_massive_results"))
    args = parser.parse_args()
    render_clean_study1_report(args.exp_root)


if __name__ == "__main__":
    main()
