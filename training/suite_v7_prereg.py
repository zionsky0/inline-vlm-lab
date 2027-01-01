"""Study 6 (v7_prereg) Pre-Registered Confirmatory Replication on Unused MuirBench Inline Items.

Strictly implements `PREREGISTRATION.md`:
  - Stage `prepare`: downloads `MUIRBENCH/MUIRBENCH` (test split), excludes every `muir_idx`
    present in `runs/v6_revision_results/evals/muir720_qwen3b_interleaved_idx.jsonl`, keeps
    all complete counterpart pairs with `prompt_topology == 'inline_interleaved'` and
    `2 <= n_images <= 8` (zero sub-sampling), writes `eval.jsonl` (with images in `data/`)
    and a lightweight committable `items.jsonl` + `items.sha256` manifest.
  - Stage `eval`: runs ONLY the 4 pre-registered confirmatory jobs (`I-Idx` vs `B-Pre-Idx` on
    `Qwen/Qwen2.5-VL-3B-Instruct` and `Qwen/Qwen2.5-VL-7B-Instruct`) using `run_model_job_group`
    from `training/suite_v6_revision.py` with frozen settings (`4-bit NF4`, `fp16`, `256` vis
    tokens/image, greedy decoding, `max_new_tokens=32`, `answer_mode='mcq'`).
  - Stage `analyze`: runs ONCE after all 4 jobs finish, executing `_cluster_paired_inference`
    (10,000 Rademacher sign-flip permutations, seed 42, counterpart-pair clusters) for H1 (`3B`,
    two-sided inline > hoisted) and H2 (`7B`, cluster TOST at +/-5 pp) with step-down
    Holm-Bonferroni across {H1, H2}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from core.assets import AssetStore
from training.dataset_v5_muirbench import _pil_to_jpeg_bytes, build_muir_conversation, classify_muir_topology
from training.master_analysis import _cluster_paired_inference


def load_excluded_muir_indices(muir720_jsonl: Path) -> set[str]:
    excluded: set[str] = set()
    for ln in muir720_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        mid = str(r.get("muir_idx", "")).strip()
        if mid:
            excluded.add(mid)
    return excluded


def select_fresh_inline_pairs(
    records: list[dict[str, Any]],
    excluded_indices: set[str],
    *,
    max_images: int = 8,
) -> tuple[list[int], dict[str, Any]]:
    """Deterministically select ALL unused complete counterpart pairs with inline_interleaved topology."""
    by_idx: dict[str, int] = {str(r["idx"]): i for i, r in enumerate(records)}
    topo_cache: dict[int, str] = {}

    def _get_topo(i: int) -> str:
        if i not in topo_cache:
            r = records[i]
            opt_lines = [f"({chr(65 + k)}) {o}" for k, o in enumerate(r["options"])]
            core = f"Question: {str(r['question']).strip()}\nOptions:\n" + "\n".join(opt_lines)
            topo_cache[i] = classify_muir_topology(core)
        return topo_cache[i]

    counts = Counter()
    picked: list[int] = []
    used: set[int] = set()

    # Deterministic order by integer idx (fallback lexical)
    order = sorted(range(len(records)), key=lambda i: (0, int(records[i]["idx"])) if str(records[i]["idx"]).isdigit() else (1, str(records[i]["idx"])))

    for i in order:
        if i in used:
            continue
        r = records[i]
        mid = str(r["idx"])
        if mid in excluded_indices:
            counts["excluded_seen_in_720"] += 1
            continue
        n_im = int(r["n_images"])
        if not (2 <= n_im <= max_images):
            counts["excluded_n_images"] += 1
            continue
        if _get_topo(i) != "inline_interleaved":
            counts["excluded_not_inline"] += 1
            continue

        cid = str(r.get("counterpart_idx", "")).strip()
        j = by_idx.get(cid)
        if j is None or j == i:
            counts["excluded_no_counterpart"] += 1
            continue
        if j in used:
            continue
        if str(records[j]["idx"]) in excluded_indices:
            counts["excluded_counterpart_seen_in_720"] += 1
            continue
        if not (2 <= int(records[j]["n_images"]) <= max_images):
            counts["excluded_counterpart_n_images"] += 1
            continue
        if _get_topo(j) != "inline_interleaved":
            counts["excluded_counterpart_not_inline"] += 1
            continue

        picked.extend([i, j])
        used.update([i, j])

    summary = {
        "total_source_records": len(records),
        "excluded_muir_indices_count": len(excluded_indices),
        "selected_items": len(picked),
        "selected_pairs": len(picked) // 2,
        "filter_counts": dict(sorted(counts.items())),
    }
    return picked, summary


def prepare_prereg_dataset(
    exp_root: Path,
    *,
    muir720_jsonl: Path,
    max_images: int = 8,
) -> Path:
    """Download MUIRBENCH, select all unused inline counterpart pairs, and freeze items.jsonl + SHA-256."""
    from datasets import load_dataset

    exp_root.mkdir(parents=True, exist_ok=True)
    ds_dir = exp_root / "dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)
    data_dir = exp_root / "data"
    store = AssetStore(data_dir)

    excluded = load_excluded_muir_indices(muir720_jsonl)
    ds = load_dataset("MUIRBENCH/MUIRBENCH", split="test")

    light_records = [
        {
            "idx": str(ds[i]["idx"]),
            "counterpart_idx": str(ds[i].get("counterpart_idx", "")),
            "task": str(ds[i]["task"]),
            "question": str(ds[i]["question"]),
            "options": [str(o) for o in ds[i]["options"]],
            "n_images": len(ds[i]["image_list"]),
        }
        for i in range(len(ds))
    ]
    selected_indices, filter_summary = select_fresh_inline_pairs(light_records, excluded, max_images=max_images)

    eval_path = ds_dir / "eval.jsonl"
    items_manifest_path = exp_root / "items.jsonl"
    task_counts: Counter[str] = Counter()
    n_img_counts: Counter[int] = Counter()

    with eval_path.open("w", encoding="utf-8") as efh, items_manifest_path.open("w", encoding="utf-8") as mfh:
        for row_i in selected_indices:
            row = ds[row_i]
            muir_idx = str(row["idx"])
            sid = f"muir_{int(muir_idx):04d}" if muir_idx.isdigit() else f"muir_{muir_idx}"
            imgs = row["image_list"]
            asset_ids: list[str] = []
            for k, pil_im in enumerate(imgs):
                jpg = _pil_to_jpeg_bytes(pil_im)
                meta = store.ingest_image_bytes(
                    jpg,
                    filename=f"{sid}_img{k + 1}.jpg",
                    content_type="image/jpeg",
                )
                asset_ids.append(meta.asset_id)

            options = [str(o) for o in row["options"]]
            ans = str(row["answer"]).strip().upper()
            conv, topology = build_muir_conversation(
                sample_id=sid,
                question=str(row["question"]),
                options=options,
                asset_ids=asset_ids,
            )
            assert topology == "inline_interleaved", f"Unexpected topology for {sid}: {topology}"
            all_letters = [chr(65 + k) for k in range(len(options))]
            distractors = [lt for lt in all_letters if lt != ans]

            rec = {
                "sample_id": sid,
                "muir_idx": muir_idx,
                "counterpart_idx": str(row.get("counterpart_idx", "")),
                "split": "test",
                "task_type": str(row["task"]),
                "image_relation": str(row.get("image_relation", "")),
                "image_type": str(row.get("image_type", "")),
                "prompt_topology": topology,
                "n_images": len(asset_ids),
                "conversation": conv.model_dump(mode="json"),
                "expected_answer": ans,
                "distractor_answers": distractors,
            }
            efh.write(json.dumps(rec) + "\n")

            manifest_row = {
                "sample_id": sid,
                "muir_idx": muir_idx,
                "counterpart_idx": str(row.get("counterpart_idx", "")),
                "task_type": str(row["task"]),
                "prompt_topology": topology,
                "n_images": len(asset_ids),
                "expected_answer": ans,
            }
            mfh.write(json.dumps(manifest_row) + "\n")
            task_counts[str(row["task"])] += 1
            n_img_counts[len(asset_ids)] += 1

    sha256 = hashlib.sha256(items_manifest_path.read_bytes()).hexdigest()
    (exp_root / "items.sha256").write_text(f"{sha256}  items.jsonl\n", encoding="utf-8")

    metadata = {
        **filter_summary,
        "items_sha256": sha256,
        "per_task": dict(sorted(task_counts.items())),
        "by_n_images": {str(k): v for k, v in sorted(n_img_counts.items())},
    }
    (exp_root / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"[STUDY 6 ITEMS FROZEN] n={len(selected_indices)} pairs={len(selected_indices)//2} sha256={sha256}", flush=True)
    return items_manifest_path


def run_prereg_evals(exp_root: Path, *, only_model: str | None = None) -> None:
    from training.suite_v6_revision import run_model_job_group

    eval_dataset = exp_root / "dataset" / "eval.jsonl"
    data_dir = exp_root / "data"
    eval_dir = exp_root / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)

    qwen3b = "Qwen/Qwen2.5-VL-3B-Instruct"
    qwen7b = "Qwen/Qwen2.5-VL-7B-Instruct"
    groups: dict[str, list[dict[str, Any]]] = {
        qwen3b: [
            {"job_name": "s6_qwen3b_interleaved_idx", "eval_dataset": str(eval_dataset), "layout": "interleaved", "indexing": "explicit_tags", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
            {"job_name": "s6_qwen3b_batched_idx", "eval_dataset": str(eval_dataset), "layout": "batched_prefix", "indexing": "explicit_tags", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
        ],
        qwen7b: [
            {"job_name": "s6_qwen7b_interleaved_idx", "eval_dataset": str(eval_dataset), "layout": "interleaved", "indexing": "explicit_tags", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
            {"job_name": "s6_qwen7b_batched_idx", "eval_dataset": str(eval_dataset), "layout": "batched_prefix", "indexing": "explicit_tags", "answer_mode": "mcq", "max_new_tokens": 32, "probe": False},
        ],
    }

    if only_model is not None:
        run_model_job_group(model_id=only_model, jobs=groups[only_model], data_dir=data_dir, eval_dir=eval_dir)
        return

    for model_id in groups:
        cmd = [
            sys.executable,
            "-m",
            "training.suite_v7_prereg",
            "--stage",
            "eval",
            "--exp-root",
            str(exp_root),
            "--only-model",
            model_id,
        ]
        print(f"\n[S6 SUBPROCESS] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)


def _pair_cluster_id(row: dict[str, Any]) -> str:
    mid = str(row.get("muir_idx", "")).strip()
    cid = str(row.get("counterpart_idx", "")).strip()
    if mid.isdigit() and cid.isdigit():
        lo, hi = sorted((int(mid), int(cid)))
        return f"muir_pair_{lo:04d}_{hi:04d}"
    return str(row["sample_id"])


def analyze_prereg(exp_root: Path) -> dict[str, Any]:
    """Run the fixed-plan confirmatory analysis (H1 + H2, Holm across the 2 tests) ONCE after both models finish."""
    eval_dir = exp_root / "evals"
    required = [
        "s6_qwen3b_interleaved_idx",
        "s6_qwen3b_batched_idx",
        "s6_qwen7b_interleaved_idx",
        "s6_qwen7b_batched_idx",
    ]
    loaded: dict[str, dict[str, dict[str, Any]]] = {}
    for name in required:
        p = eval_dir / f"{name}.jsonl"
        if not p.is_file():
            raise FileNotFoundError(f"Refusing to peek: missing confirmatory log {p}")
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        loaded[name] = {r["sample_id"]: r for r in rows}

    def _eval_model(inter_key: str, batch_key: str) -> dict[str, Any]:
        inter, batch = loaded[inter_key], loaded[batch_key]
        keys = sorted(set(inter) & set(batch))
        clusters: dict[str, list[float]] = defaultdict(list)
        by_task: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
        i_ok = b_ok = i_only = b_only = 0
        for k in keys:
            ei = bool(inter[k]["exact_match"])
            eb = bool(batch[k]["exact_match"])
            i_ok += int(ei)
            b_ok += int(eb)
            if ei and not eb:
                i_only += 1
            elif eb and not ei:
                b_only += 1
            clusters[_pair_cluster_id(inter[k])].append(float(ei) - float(eb))
            by_task[str(inter[k]["task_type"])].append((ei, eb))

        inf = _cluster_paired_inference(clusters, n_perm=10000, n_boot=2000, seed=42)
        acc_i = round(100.0 * i_ok / len(keys), 2)
        acc_b = round(100.0 * b_ok / len(keys), 2)
        task_breakdown = {
            t: {
                "n": len(vs),
                "acc_i": round(100.0 * sum(a for a, _ in vs) / len(vs), 1),
                "acc_b": round(100.0 * sum(b for _, b in vs) / len(vs), 1),
                "delta_pp": round(100.0 * (sum(a for a, _ in vs) - sum(b for _, b in vs)) / len(vs), 1),
            }
            for t, vs in sorted(by_task.items())
        }
        return {
            "n_items": len(keys),
            "acc_interleaved": acc_i,
            "acc_batched": acc_b,
            "delta_pp": round(acc_i - acc_b, 2),
            "i_only": i_only,
            "b_only": b_only,
            **inf,
            "exploratory_by_task": task_breakdown,
        }

    h1 = _eval_model("s6_qwen3b_interleaved_idx", "s6_qwen3b_batched_idx")
    h2 = _eval_model("s6_qwen7b_interleaved_idx", "s6_qwen7b_batched_idx")

    # Step-down Holm-Bonferroni across the 2 confirmatory tests: H1 (p_cluster_perm) and H2 (p_tost_5pp)
    raw_ps = [("H1_3B_inline_gt_hoisted", h1["p_cluster_perm"]), ("H2_7B_tost_5pp", h2["p_tost_5pp"])]
    ordered = sorted(raw_ps, key=lambda x: x[1])
    holm: dict[str, float] = {}
    running_max = 0.0
    m = len(ordered)
    for rank, (hid, p_val) in enumerate(ordered):
        adj = min(1.0, p_val * (m - rank))
        running_max = max(running_max, adj)
        holm[hid] = round(running_max, 6)

    h1["p_holm"] = holm["H1_3B_inline_gt_hoisted"]
    h1["supported"] = bool(h1["delta_pp"] > 0 and h1["p_holm"] < 0.05)

    h2["p_holm"] = holm["H2_7B_tost_5pp"]
    h2["supported"] = bool(h2["p_holm"] < 0.05 and h2["ci90_pp"][0] > -5.0 and h2["ci90_pp"][1] < 5.0)

    out = {"H1_qwen3b": h1, "H2_qwen7b": h2, "holm_adjusted": holm}
    (exp_root / "s6_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# Study 6 — Pre-Registered Confirmatory Replication Results",
        "",
        "Fixed analysis per `PREREGISTRATION.md` (pair-clustered Rademacher sign-flip, 10,000 permutations, seed 42; Holm-Bonferroni across H1 and H2).",
        "",
        "| Hypothesis | Model | Items (`K` Pairs) | `I-Idx` | `B-Pre-Idx` | Δ `[95% CI]` | 90% CI | Raw p | Holm p | Verdict |",
        "|---|---|---:|---:|---:|---|---|---:|---:|---|",
        f"| **H1** (Inline > Hoisted) | `Qwen2.5-VL-3B` | {h1['n_items']} (`{h1['n_clusters']}`) | {h1['acc_interleaved']:.2f}% | {h1['acc_batched']:.2f}% | **{h1['delta_pp']:+.2f} pp** `[{h1['delta_ci95_pp'][0]:+.2f}, {h1['delta_ci95_pp'][1]:+.2f}]` | `[{h1['ci90_pp'][0]:+.2f}, {h1['ci90_pp'][1]:+.2f}]` | {h1['p_cluster_perm']:.6f} | **{h1['p_holm']:.6f}** | **{'SUPPORTED' if h1['supported'] else 'NOT SUPPORTED'}** |",
        f"| **H2** (TOST ±5 pp) | `Qwen2.5-VL-7B` | {h2['n_items']} (`{h2['n_clusters']}`) | {h2['acc_interleaved']:.2f}% | {h2['acc_batched']:.2f}% | **{h2['delta_pp']:+.2f} pp** `[{h2['delta_ci95_pp'][0]:+.2f}, {h2['delta_ci95_pp'][1]:+.2f}]` | `[{h2['ci90_pp'][0]:+.2f}, {h2['ci90_pp'][1]:+.2f}]` | {h2['p_tost_5pp']:.6f} | **{h2['p_holm']:.6f}** | **{'SUPPORTED' if h2['supported'] else 'NOT SUPPORTED'}** |",
        "",
        f"*(7B two-sided difference test for reference: p_clust = {h2['p_cluster_perm']:.6f}; 3B TOST ±5 pp: p = {h1['p_tost_5pp']:.6f}.)*",
        "",
        "## Exploratory Per-Task Breakdown",
        "",
        "| Task | `n` | 3B `I-Idx` vs `B-Pre-Idx` (Δ) | 7B `I-Idx` vs `B-Pre-Idx` (Δ) |",
        "|---|---:|---|---|",
    ]
    for task in sorted(h1["exploratory_by_task"].keys()):
        t3 = h1["exploratory_by_task"][task]
        t7 = h2["exploratory_by_task"][task]
        md_lines.append(
            f"| {task} | {t3['n']} | {t3['acc_i']:.1f}% vs {t3['acc_b']:.1f}% ({t3['delta_pp']:+.1f} pp) | "
            f"{t7['acc_i']:.1f}% vs {t7['acc_b']:.1f}% ({t7['delta_pp']:+.1f} pp) |"
        )
    report_path = exp_root / "s6_report.md"
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[STUDY 6 REPORT WRITTEN] {report_path}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Study 6 pre-registered confirmatory MuirBench replication.")
    parser.add_argument("--stage", choices=["prepare", "eval", "analyze"], required=True)
    parser.add_argument("--exp-root", type=Path, required=True)
    parser.add_argument(
        "--muir720-jsonl",
        type=Path,
        default=Path("runs/v6_revision_results/evals/muir720_qwen3b_interleaved_idx.jsonl"),
    )
    parser.add_argument("--only-model", type=str, default=None)
    args = parser.parse_args()

    if args.stage == "prepare":
        prepare_prereg_dataset(args.exp_root, muir720_jsonl=args.muir720_jsonl)
    elif args.stage == "eval":
        run_prereg_evals(args.exp_root, only_model=args.only_model)
    else:
        analyze_prereg(args.exp_root)


if __name__ == "__main__":
    main()
