"""Master Multi-Study Statistical Aggregator & Publication Figure Generator (Studies 1–5).

Reads all raw `.jsonl` evaluation logs across:
  - Study 1 (`runs/t4_massive_results/evals`, clean split `permutation_seed=None`, n=190)
  - Study 2 (`runs/v2_results/evals`, Direct Readout 3-seed QLoRA + 3B/7B, n=240)
  - Study 3 (`runs/v3_cot_results/evals` + `frontier_evals`, CoT Scratchpad 3-seed QLoRA + 3B/7B + Gemini 3.5 Flash, n=240)
  - Study 4 (`runs/v4_v5_results/evals`, Cross-Architecture 1D-RoPE SmolVLM2-2.2B & LLaVA-Interleave-7B vs 3D-MRoPE Qwen2.5-VL-3B/7B)
  - Study 5 (`runs/v4_v5_results/evals` + `frontier_evals`, Real-World 12-Task MuirBench across 5 VLMs, n=240)

Outputs:
  - `runs/master_stats.json` (single source of truth for every number, bootstrap CI, cluster-robust p-value, swap count, and token budget)
  - High-DPI PNG (`300 dpi`) + Vector PDF figures in `paper/figures/` and `paper/latex/figures/`
"""

from __future__ import annotations

import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from training.analyze import bootstrap_ci, exact_mcnemar_pvalue


def _load_jsonl_dir(d: Path, *, clean_only: bool = False) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.jsonl")):
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if clean_only:
            rows = [r for r in rows if r.get("permutation_seed") is None]
        if rows:
            out[p.stem] = rows
    return out


def _cluster_id_for_row(row: dict[str, Any], muir_pair_map: dict[str, str] | None = None) -> str:
    if row.get("twin_group_id"):
        return str(row["twin_group_id"])
    sid = str(row.get("sample_id", ""))
    if muir_pair_map and sid in muir_pair_map:
        return muir_pair_map[sid]
    return re.sub(r"_(orig|perm)$", "", sid)


def _cluster_paired_inference(
    cluster_diffs: dict[str, list[float]],
    *,
    n_perm: int = 50000,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Cluster-level paired Rademacher sign-flip permutation p-value + 2,000-resample cluster bootstrap 95% CI (in pp)."""
    if not cluster_diffs:
        return {
            "n_clusters": 0,
            "cluster_a_better": 0,
            "cluster_b_better": 0,
            "cluster_ties": 0,
            "p_cluster_perm": 1.0,
            "delta_ci95_pp": [0.0, 0.0],
        }
    keys = sorted(cluster_diffs.keys())
    means = [sum(cluster_diffs[k]) / len(cluster_diffs[k]) for k in keys]
    g_count = len(means)
    obs = abs(sum(means) / g_count)

    nonzero = [d for d in means if abs(d) > 1e-12]
    a_bet = sum(1 for d in means if d > 1e-12)
    b_bet = sum(1 for d in means if d < -1e-12)
    ties = g_count - a_bet - b_bet
    k_nz = len(nonzero)

    if k_nz == 0:
        p_perm = 1.0
    elif k_nz <= 18:
        # Exact enumeration of all 2^k_nz Rademacher sign flips
        tot_cfg = 1 << k_nz
        extreme = 0
        obs_sum = abs(sum(nonzero))
        for mask in range(tot_cfg):
            s_val = 0.0
            for idx_bit, d_val in enumerate(nonzero):
                s_val += d_val if ((mask >> idx_bit) & 1) else -d_val
            if abs(s_val) >= obs_sum - 1e-12:
                extreme += 1
        p_perm = extreme / tot_cfg
    else:
        rng = random.Random(seed)
        obs_sum = abs(sum(nonzero))
        extreme = 0
        for _ in range(n_perm):
            s_val = sum(d_val if rng.getrandbits(1) else -d_val for d_val in nonzero)
            if abs(s_val) >= obs_sum - 1e-12:
                extreme += 1
        p_perm = (extreme + 1) / (n_perm + 1)

    # Cluster bootstrap 95% CI on mean delta (percentage points)
    rng_b = random.Random(seed + 101)
    boot_means: list[float] = []
    for _ in range(n_boot):
        sample_sum = sum(means[rng_b.randrange(g_count)] for _ in range(g_count))
        boot_means.append((sample_sum / g_count) * 100.0)
    boot_means.sort()
    lo_idx = max(0, int(0.025 * n_boot))
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    return {
        "n_clusters": g_count,
        "cluster_a_better": a_bet,
        "cluster_b_better": b_bet,
        "cluster_ties": ties,
        "p_cluster_perm": round(float(p_perm), 6),
        "delta_ci95_pp": [round(boot_means[lo_idx], 2), round(boot_means[hi_idx], 2)],
    }


def _approx_gen_tokens(row: dict[str, Any]) -> float:
    if row.get("candidates_tokens") is not None and int(row["candidates_tokens"]) > 0:
        return float(row["candidates_tokens"])
    txt = str(row.get("prediction_raw") or row.get("raw_output") or row.get("prediction") or "").strip()
    if not txt:
        return 1.0
    return max(1.0, round(len(txt) / 3.6, 2))


def _job_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    vals = [1.0 if r.get("exact_match") else 0.0 for r in rows]
    mean_acc, lo, hi = bootstrap_ci(vals)
    swaps = sum(1 for r in rows if r.get("attribute_swap") or r.get("is_attr_swap_error"))
    toks = [_approx_gen_tokens(r) for r in rows]
    by_task: dict[str, list[float]] = defaultdict(list)
    by_n: dict[int, list[float]] = defaultdict(list)
    for r in rows:
        by_task[str(r.get("task_type", "unknown"))].append(1.0 if r.get("exact_match") else 0.0)
        if r.get("n_images") is not None:
            by_n[int(r["n_images"])].append(1.0 if r.get("exact_match") else 0.0)
    out: dict[str, Any] = {
        "n": len(rows),
        "acc": round(mean_acc * 100.0, 2),
        "ci95": [round(lo * 100.0, 2), round(hi * 100.0, 2)],
        "swaps": swaps,
        "swap_rate": round(swaps / len(rows) * 100.0, 2),
        "mean_gen_tokens_est": round(sum(toks) / len(toks), 1),
        "by_task": {k: round(sum(v) / len(v) * 100.0, 2) for k, v in sorted(by_task.items())},
        "by_n": {str(k): round(sum(v) / len(v) * 100.0, 2) for k, v in sorted(by_n.items())},
    }
    op_rows = [r for r in rows if r.get("operand_exact_match") is not None]
    if op_rows:
        out["operand_exact"] = round(
            sum(1.0 if r["operand_exact_match"] else 0.0 for r in op_rows) / len(op_rows) * 100.0, 2
        )
    slot_rows = [r for r in rows if r.get("operand_slot_acc") is not None]
    if slot_rows:
        out["operand_slot"] = round(
            sum(float(r["operand_slot_acc"]) for r in slot_rows) / len(slot_rows) * 100.0, 2
        )
    lat_rows = [float(r["latency_ms"]) for r in rows if r.get("latency_ms") is not None]
    if lat_rows:
        out["mean_latency_ms"] = round(sum(lat_rows) / len(lat_rows), 1)
    return out


def _paired_mcnemar(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    *,
    metric: str = "exact_match",
    filter_fn: Callable[[dict[str, Any]], bool] | None = None,
    muir_pair_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    ra_map = {
        r["sample_id"]: r
        for r in rows_a
        if (filter_fn is None or filter_fn(r)) and r.get(metric) is not None
    }
    rb_map = {
        r["sample_id"]: r
        for r in rows_b
        if (filter_fn is None or filter_fn(r)) and r.get(metric) is not None
    }
    keys = sorted(set(ra_map) & set(rb_map))
    n = len(keys)
    if n == 0:
        return {"n": 0, "acc_a": 0.0, "acc_b": 0.0, "delta_pp": 0.0, "a_only": 0, "b_only": 0, "p": 1.0}
    ma = {k: bool(ra_map[k].get(metric)) for k in keys}
    mb = {k: bool(rb_map[k].get(metric)) for k in keys}
    acc_a = sum(1 for k in keys if ma[k]) / n
    acc_b = sum(1 for k in keys if mb[k]) / n
    ao = sum(1 for k in keys if ma[k] and not mb[k])
    bo = sum(1 for k in keys if mb[k] and not ma[k])

    cluster_diffs: dict[str, list[float]] = defaultdict(list)
    for k in keys:
        cid = _cluster_id_for_row(ra_map[k], muir_pair_map)
        cluster_diffs[cid].append((1.0 if ma[k] else 0.0) - (1.0 if mb[k] else 0.0))
    c_inf = _cluster_paired_inference(cluster_diffs)

    _, lo_a, hi_a = bootstrap_ci([1.0 if ma[k] else 0.0 for k in keys])
    _, lo_b, hi_b = bootstrap_ci([1.0 if mb[k] else 0.0 for k in keys])
    return {
        "n": n,
        "acc_a": round(acc_a * 100.0, 2),
        "ci95_a": [round(lo_a * 100.0, 2), round(hi_a * 100.0, 2)],
        "acc_b": round(acc_b * 100.0, 2),
        "ci95_b": [round(lo_b * 100.0, 2), round(hi_b * 100.0, 2)],
        "delta_pp": round((acc_a - acc_b) * 100.0, 2),
        "a_only": ao,
        "b_only": bo,
        "p": exact_mcnemar_pvalue(ao, bo),
        **c_inf,
    }


def _pooled_multiseed_mcnemar(
    jobs: dict[str, list[dict[str, Any]]],
    a_tpl: str,
    b_tpl: str,
    seeds: tuple[int, ...] = (42, 43, 44),
    *,
    metric: str = "exact_match",
    filter_fn: Callable[[dict[str, Any]], bool] | None = None,
) -> dict[str, Any]:
    per_seed_a: list[float] = []
    per_seed_b: list[float] = []
    ao_tot, bo_tot, n_tot = 0, 0, 0
    swaps_a, swaps_b = 0, 0
    cluster_diffs: dict[str, list[float]] = defaultdict(list)

    for s in seeds:
        ka, kb = a_tpl.format(s=s), b_tpl.format(s=s)
        if ka not in jobs or kb not in jobs:
            continue
        res = _paired_mcnemar(jobs[ka], jobs[kb], metric=metric, filter_fn=filter_fn)
        if res["n"] > 0:
            per_seed_a.append(res["acc_a"])
            per_seed_b.append(res["acc_b"])
            ao_tot += res["a_only"]
            bo_tot += res["b_only"]
            n_tot += res["n"]
            swaps_a += sum(
                1 for r in jobs[ka] if (filter_fn is None or filter_fn(r)) and (r.get("attribute_swap") or r.get("is_attr_swap_error"))
            )
            swaps_b += sum(
                1 for r in jobs[kb] if (filter_fn is None or filter_fn(r)) and (r.get("attribute_swap") or r.get("is_attr_swap_error"))
            )
            ra_map = {
                r["sample_id"]: r
                for r in jobs[ka]
                if (filter_fn is None or filter_fn(r)) and r.get(metric) is not None
            }
            rb_map = {
                r["sample_id"]: r
                for r in jobs[kb]
                if (filter_fn is None or filter_fn(r)) and r.get(metric) is not None
            }
            for sid in sorted(set(ra_map) & set(rb_map)):
                cid = _cluster_id_for_row(ra_map[sid])
                va = 1.0 if ra_map[sid].get(metric) else 0.0
                vb = 1.0 if rb_map[sid].get(metric) else 0.0
                cluster_diffs[cid].append(va - vb)

    if not per_seed_a:
        return {"n": 0}
    c_inf = _cluster_paired_inference(cluster_diffs)
    return {
        "seeds": len(per_seed_a),
        "n_pooled": n_tot,
        "mean_a": round(statistics.mean(per_seed_a), 2),
        "sd_a": round(statistics.stdev(per_seed_a) if len(per_seed_a) > 1 else 0.0, 2),
        "mean_b": round(statistics.mean(per_seed_b), 2),
        "sd_b": round(statistics.stdev(per_seed_b) if len(per_seed_b) > 1 else 0.0, 2),
        "delta_pp": round(statistics.mean(per_seed_a) - statistics.mean(per_seed_b), 2),
        "a_only": ao_tot,
        "b_only": bo_tot,
        "swaps_a": swaps_a,
        "swaps_b": swaps_b,
        "p": exact_mcnemar_pvalue(ao_tot, bo_tot),
        **c_inf,
    }


def _layer_delta_curve(
    rows_interleaved: list[dict[str, Any]],
    rows_batched: list[dict[str, Any]],
) -> list[dict[str, float]]:
    ent_i: dict[int, list[float]] = defaultdict(list)
    ent_b: dict[int, list[float]] = defaultdict(list)
    for r in rows_interleaved:
        for lp in r.get("layer_profile") or []:
            ent_i[int(lp["layer"])].append(float(lp["entropy"]))
    for r in rows_batched:
        for lp in r.get("layer_profile") or []:
            ent_b[int(lp["layer"])].append(float(lp["entropy"]))
    common_layers = sorted(set(ent_i) & set(ent_b))
    if not common_layers:
        return []
    max_l = max(1, max(common_layers))
    out = []
    for l in common_layers:
        mi = sum(ent_i[l]) / len(ent_i[l])
        mb = sum(ent_b[l]) / len(ent_b[l])
        out.append(
            {
                "layer": l,
                "depth_norm": round(l / max_l, 4),
                "n_interleaved": len(ent_i[l]),
                "n_batched": len(ent_b[l]),
                "h_interleaved": round(mi, 5),
                "h_batched": round(mb, 5),
                "delta_h": round(mb - mi, 5),
            }
        )
    return out


def _p_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _save_dual(fig: Any, stem: str, dirs: list[Path]) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.png", dpi=300, bbox_inches="tight")
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight")


def _load_muir_pair_map(repo_root: Path) -> dict[str, str]:
    ds_p = repo_root / "runs/v4_v5_results/dataset_muirbench/eval.jsonl"
    if not ds_p.is_file():
        return {}
    out: dict[str, str] = {}
    for ln in ds_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        sid = str(r["sample_id"])
        mid = str(r.get("muir_idx", sid))
        cid = str(r.get("counterpart_idx", "")).strip()
        if cid and cid.isdigit() and mid.isdigit():
            lo, hi = sorted((int(mid), int(cid)))
            out[sid] = f"muir_pair_{lo:04d}_{hi:04d}"
        else:
            out[sid] = sid
    return out


def run_master_analysis(repo_root: Path) -> dict[str, Any]:
    s1_jobs = _load_jsonl_dir(repo_root / "runs/t4_massive_results/evals", clean_only=True)
    v2_jobs = _load_jsonl_dir(repo_root / "runs/v2_results/evals")
    v3_jobs = {
        **_load_jsonl_dir(repo_root / "runs/v3_cot_results/evals"),
        **_load_jsonl_dir(repo_root / "runs/v3_cot_results/frontier_evals"),
    }
    v45_jobs = {
        **_load_jsonl_dir(repo_root / "runs/v4_v5_results/evals"),
        **_load_jsonl_dir(repo_root / "runs/v4_v5_results/frontier_evals"),
    }
    muir_pair_map = _load_muir_pair_map(repo_root)

    total_evals = (
        sum(len(v) for v in s1_jobs.values())
        + sum(len(v) for v in v2_jobs.values())
        + sum(len(v) for v in v3_jobs.values())
        + sum(len(v) for v in v45_jobs.values())
    )

    stats: dict[str, Any] = {
        "total_clean_evaluations": total_evals,
        "sample_counts_by_study": {
            "study1_clean": sum(len(v) for v in s1_jobs.values()),
            "study2_direct": sum(len(v) for v in v2_jobs.values()),
            "study3_cot": sum(len(v) for v in v3_jobs.values()),
            "study4_5_cross_and_muir": sum(len(v) for v in v45_jobs.values()),
        },
        "job_counts": {
            "study1": len(s1_jobs),
            "study2_direct": len(v2_jobs),
            "study3_cot": len(v3_jobs),
            "study4_5_cross_and_muir": len(v45_jobs),
        },
        "study1": {},
        "study2_direct": {},
        "study3_cot": {},
        "study4_cross_arch": {},
        "study5_muirbench": {},
        "mechanistic_curves": {},
    }

    # --- Study 1 Clean Summary ---
    s1_comp_fn = lambda r: r.get("task_type") in ("arith_chain", "visual_diff")
    s1_arith_fn = lambda r: r.get("task_type") == "arith_chain"
    if "base_interleaved_idx" in s1_jobs and "base_batched_idx" in s1_jobs:
        stats["study1"]["base_idx"] = _paired_mcnemar(s1_jobs["base_interleaved_idx"], s1_jobs["base_batched_idx"])
    if "base_interleaved_none" in s1_jobs and "base_batched_none" in s1_jobs:
        stats["study1"]["base_none"] = _paired_mcnemar(s1_jobs["base_interleaved_none"], s1_jobs["base_batched_none"])
    if "model_a_on_interleaved_idx" in s1_jobs and "model_b_on_batched_idx" in s1_jobs:
        stats["study1"]["qlora_in_layout"] = {
            "all": _paired_mcnemar(s1_jobs["model_a_on_interleaved_idx"], s1_jobs["model_b_on_batched_idx"]),
            "arith_chain": _paired_mcnemar(s1_jobs["model_a_on_interleaved_idx"], s1_jobs["model_b_on_batched_idx"], filter_fn=s1_arith_fn),
            "compositional": _paired_mcnemar(s1_jobs["model_a_on_interleaved_idx"], s1_jobs["model_b_on_batched_idx"], filter_fn=s1_comp_fn),
        }
    if "model_a_transfer_batched_idx" in s1_jobs and "model_b_transfer_interleaved_idx" in s1_jobs:
        stats["study1"]["qlora_transfer"] = {
            "all": _paired_mcnemar(s1_jobs["model_a_transfer_batched_idx"], s1_jobs["model_b_transfer_interleaved_idx"]),
            "compositional": _paired_mcnemar(s1_jobs["model_a_transfer_batched_idx"], s1_jobs["model_b_transfer_interleaved_idx"], filter_fn=s1_comp_fn),
        }

    # --- Study 2 & Study 3 Shared Task Filters ---
    inline_fn = lambda r: r.get("task_type") in ("svhn_arith", "visual_program")
    svhn_fn = lambda r: r.get("task_type") == "svhn_arith"
    prog_fn = lambda r: r.get("task_type") == "visual_program"
    rcpt_fn = lambda r: r.get("task_type") == "receipt_audit"
    ood_inline_fn = lambda r: r.get("task_type") in ("svhn_arith", "visual_program") and int(r["n_images"]) >= 7

    # --- Study 2 Direct Readout Summary ---
    if v2_jobs:
        stats["study2_direct"]["qlora_3seed"] = {
            "all": _pooled_multiseed_mcnemar(v2_jobs, "model_a_s{s}_in", "model_b_s{s}_in"),
            "inline_ops": _pooled_multiseed_mcnemar(v2_jobs, "model_a_s{s}_in", "model_b_s{s}_in", filter_fn=inline_fn),
            "svhn_arith": _pooled_multiseed_mcnemar(v2_jobs, "model_a_s{s}_in", "model_b_s{s}_in", filter_fn=svhn_fn),
            "visual_program": _pooled_multiseed_mcnemar(v2_jobs, "model_a_s{s}_in", "model_b_s{s}_in", filter_fn=prog_fn),
            "receipt_audit": _pooled_multiseed_mcnemar(v2_jobs, "model_a_s{s}_in", "model_b_s{s}_in", filter_fn=rcpt_fn),
            "transfer_all": _pooled_multiseed_mcnemar(v2_jobs, "model_a_s{s}_xfer", "model_b_s{s}_xfer"),
        }
        v2_toks = [
            _approx_gen_tokens(r)
            for s in (42, 43, 44)
            for k in (f"model_a_s{s}_in", f"model_b_s{s}_in")
            for r in v2_jobs.get(k, [])
        ]
        if v2_toks:
            stats["study2_direct"]["mean_gen_tokens_est"] = round(sum(v2_toks) / len(v2_toks), 1)
        if "model_a_s42_in" in v2_jobs and "model_b_s42_in" in v2_jobs:
            c_v2 = _layer_delta_curve(v2_jobs["model_a_s42_in"], v2_jobs["model_b_s42_in"])
            if c_v2:
                stats["mechanistic_curves"]["qwen3b_v2_qlora"] = c_v2

    # --- Study 3 CoT Statistics ---
    for metric in ("exact_match", "operand_exact_match"):
        stats["study3_cot"][f"qlora_3seed_{metric}"] = {
            "all": _pooled_multiseed_mcnemar(v3_jobs, "model_a_cot_s{s}_in", "model_b_cot_s{s}_in", metric=metric),
            "inline_ops": _pooled_multiseed_mcnemar(v3_jobs, "model_a_cot_s{s}_in", "model_b_cot_s{s}_in", metric=metric, filter_fn=inline_fn),
            "svhn_arith": _pooled_multiseed_mcnemar(v3_jobs, "model_a_cot_s{s}_in", "model_b_cot_s{s}_in", metric=metric, filter_fn=svhn_fn),
            "visual_program": _pooled_multiseed_mcnemar(v3_jobs, "model_a_cot_s{s}_in", "model_b_cot_s{s}_in", metric=metric, filter_fn=prog_fn),
            "receipt_audit": _pooled_multiseed_mcnemar(v3_jobs, "model_a_cot_s{s}_in", "model_b_cot_s{s}_in", metric=metric, filter_fn=rcpt_fn),
            "ood_inline": _pooled_multiseed_mcnemar(v3_jobs, "model_a_cot_s{s}_in", "model_b_cot_s{s}_in", metric=metric, filter_fn=ood_inline_fn),
            "transfer_all": _pooled_multiseed_mcnemar(v3_jobs, "model_a_cot_s{s}_xfer", "model_b_cot_s{s}_xfer", metric=metric),
            "transfer_inline": _pooled_multiseed_mcnemar(v3_jobs, "model_a_cot_s{s}_xfer", "model_b_cot_s{s}_xfer", metric=metric, filter_fn=inline_fn),
            "transfer_ood_inline": _pooled_multiseed_mcnemar(v3_jobs, "model_a_cot_s{s}_xfer", "model_b_cot_s{s}_xfer", metric=metric, filter_fn=ood_inline_fn),
            "transfer_receipt_audit": _pooled_multiseed_mcnemar(v3_jobs, "model_a_cot_s{s}_xfer", "model_b_cot_s{s}_xfer", metric=metric, filter_fn=rcpt_fn),
        }

    # Test-time layout main effect on receipt_audit across all 6 CoT QLoRA models (A->I vs A->B, B->I vs B->B)
    rcpt_inter_tot, rcpt_batch_tot, rcpt_ao, rcpt_bo = 0, 0, 0, 0
    rcpt_cluster_diffs: dict[str, list[float]] = defaultdict(list)
    for s in (42, 43, 44):
        for inter_k, batch_k in (
            (f"model_a_cot_s{s}_in", f"model_a_cot_s{s}_xfer"),
            (f"model_b_cot_s{s}_xfer", f"model_b_cot_s{s}_in"),
        ):
            if inter_k in v3_jobs and batch_k in v3_jobs:
                r_test = _paired_mcnemar(v3_jobs[inter_k], v3_jobs[batch_k], filter_fn=rcpt_fn)
                rcpt_inter_tot += round(r_test["acc_a"] * r_test["n"] / 100.0)
                rcpt_batch_tot += round(r_test["acc_b"] * r_test["n"] / 100.0)
                rcpt_ao += r_test["a_only"]
                rcpt_bo += r_test["b_only"]
                mi_map = {r["sample_id"]: r for r in v3_jobs[inter_k] if rcpt_fn(r)}
                mb_map = {r["sample_id"]: r for r in v3_jobs[batch_k] if rcpt_fn(r)}
                for sid in sorted(set(mi_map) & set(mb_map)):
                    cid = _cluster_id_for_row(mi_map[sid])
                    rcpt_cluster_diffs[cid].append(
                        (1.0 if mi_map[sid].get("exact_match") else 0.0)
                        - (1.0 if mb_map[sid].get("exact_match") else 0.0)
                    )
    if rcpt_inter_tot or rcpt_batch_tot:
        stats["study3_cot"]["receipt_test_layout_main_effect_480"] = {
            "n_pairs": 480,
            "interleaved_test_correct": rcpt_inter_tot,
            "batched_test_correct": rcpt_batch_tot,
            "interleaved_test_acc": round(rcpt_inter_tot / 480 * 100.0, 2),
            "batched_test_acc": round(rcpt_batch_tot / 480 * 100.0, 2),
            "interleaved_only": rcpt_ao,
            "batched_only": rcpt_bo,
            "p": exact_mcnemar_pvalue(rcpt_ao, rcpt_bo),
            **_cluster_paired_inference(rcpt_cluster_diffs),
        }

    v3_toks = [
        _approx_gen_tokens(r)
        for s in (42, 43, 44)
        for k in (f"model_a_cot_s{s}_in", f"model_b_cot_s{s}_in")
        for r in v3_jobs.get(k, [])
    ]
    if v3_toks:
        stats["study3_cot"]["mean_gen_tokens_est"] = round(sum(v3_toks) / len(v3_toks), 1)

    for pref in ("base3b_cot", "base7b_cot", "gemini35flash_cot"):
        for suf in ("idx", "none"):
            ka, kb = f"{pref}_interleaved_{suf}", f"{pref}_batched_{suf}"
            if ka in v3_jobs:
                stats["study3_cot"][f"{ka}_summary"] = _job_summary(v3_jobs[ka])
            if kb in v3_jobs:
                stats["study3_cot"][f"{kb}_summary"] = _job_summary(v3_jobs[kb])
            if ka in v3_jobs and kb in v3_jobs:
                stats["study3_cot"][f"{pref}_{suf}_paired"] = {
                    "all": _paired_mcnemar(v3_jobs[ka], v3_jobs[kb]),
                    "inline_ops": _paired_mcnemar(v3_jobs[ka], v3_jobs[kb], filter_fn=inline_fn),
                    "svhn_arith": _paired_mcnemar(v3_jobs[ka], v3_jobs[kb], filter_fn=svhn_fn),
                    "visual_program": _paired_mcnemar(v3_jobs[ka], v3_jobs[kb], filter_fn=prog_fn),
                    "receipt_audit": _paired_mcnemar(v3_jobs[ka], v3_jobs[kb], filter_fn=rcpt_fn),
                    "operand_exact_all": _paired_mcnemar(v3_jobs[ka], v3_jobs[kb], metric="operand_exact_match"),
                }

    # Cross-arch CoT models from v45_jobs
    for pref in ("smolvlm2_cot", "llava7b_cot"):
        ka, kb = f"{pref}_interleaved_idx", f"{pref}_batched_idx"
        if ka in v45_jobs and kb in v45_jobs:
            stats["study3_cot"][f"{pref}_idx_paired"] = {
                "all": _paired_mcnemar(v45_jobs[ka], v45_jobs[kb]),
                "inline_ops": _paired_mcnemar(v45_jobs[ka], v45_jobs[kb], filter_fn=inline_fn),
                "svhn_arith": _paired_mcnemar(v45_jobs[ka], v45_jobs[kb], filter_fn=svhn_fn),
                "visual_program": _paired_mcnemar(v45_jobs[ka], v45_jobs[kb], filter_fn=prog_fn),
                "receipt_audit": _paired_mcnemar(v45_jobs[ka], v45_jobs[kb], filter_fn=rcpt_fn),
            }
            stats["study3_cot"][f"{ka}_summary"] = _job_summary(v45_jobs[ka])
            stats["study3_cot"][f"{kb}_summary"] = _job_summary(v45_jobs[kb])

    # --- Study 4 Cross-Architecture S1 Diagnostic & 4-Model Layer Entropy ---
    s1_pairs = [
        ("qwen3b_s1", s1_jobs.get("base_interleaved_idx"), s1_jobs.get("base_batched_idx"), s1_jobs.get("base_interleaved_none"), s1_jobs.get("base_batched_none")),
        ("qwen7b_s1", v45_jobs.get("qwen7b_s1_interleaved_idx"), v45_jobs.get("qwen7b_s1_batched_idx"), v45_jobs.get("qwen7b_s1_interleaved_none"), v45_jobs.get("qwen7b_s1_batched_none")),
        ("smolvlm2_s1", v45_jobs.get("smolvlm2_s1_interleaved_idx"), v45_jobs.get("smolvlm2_s1_batched_idx"), v45_jobs.get("smolvlm2_s1_interleaved_none"), v45_jobs.get("smolvlm2_s1_batched_none")),
        ("llava7b_s1", v45_jobs.get("llava7b_s1_interleaved_idx"), v45_jobs.get("llava7b_s1_batched_idx"), v45_jobs.get("llava7b_s1_interleaved_none"), v45_jobs.get("llava7b_s1_batched_none")),
    ]
    for label, ri_idx, rb_idx, ri_none, rb_none in s1_pairs:
        entry: dict[str, Any] = {}
        if ri_idx and rb_idx:
            entry["idx"] = _paired_mcnemar(ri_idx, rb_idx)
            entry["interleaved_idx_summary"] = _job_summary(ri_idx)
            entry["batched_idx_summary"] = _job_summary(rb_idx)
            curve = _layer_delta_curve(ri_idx, rb_idx)
            if curve:
                stats["mechanistic_curves"][label] = curve
                top6 = sorted(curve, key=lambda x: x["delta_h"], reverse=True)[:6]
                bot4 = sorted(curve, key=lambda x: x["delta_h"])[:4]
                entry["top_entropy_layers"] = top6
                entry["lowest_entropy_layers"] = bot4
        if ri_none and rb_none:
            entry["none"] = _paired_mcnemar(ri_none, rb_none)
            entry["interleaved_none_summary"] = _job_summary(ri_none)
            entry["batched_none_summary"] = _job_summary(rb_none)
        if ri_idx and rb_none:
            entry["idx_vs_naive_prefix_hoist"] = _paired_mcnemar(ri_idx, rb_none)
        if entry:
            stats["study4_cross_arch"][label] = entry

    # --- Study 5 Real-World MuirBench (12 Tasks, Topological Dissociation across Models) ---
    muir_inline_fn = lambda r: r.get("prompt_topology") == "inline_interleaved"
    muir_gallery_fn = lambda r: r.get("prompt_topology") == "contiguous_gallery"

    any_muir_rows = next(
        (v45_jobs[k] for k in sorted(v45_jobs) if "_muir_" in k and len(v45_jobs[k]) == 240),
        None,
    )
    if any_muir_rows:
        topo_by_task: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "inline_interleaved": 0, "contiguous_gallery": 0})
        for r in any_muir_rows:
            t = str(r.get("task_type", "unknown"))
            tp = str(r.get("prompt_topology", "unknown"))
            topo_by_task[t]["n"] += 1
            if tp in topo_by_task[t]:
                topo_by_task[t][tp] += 1
        stats["study5_muirbench"]["task_topology_composition"] = dict(sorted(topo_by_task.items()))

    for pref in ("qwen3b_muir", "qwen7b_muir", "smolvlm2_muir", "llava7b_muir", "gemini35flash_muir"):
        m_entry: dict[str, Any] = {}
        for suf in ("idx", "none"):
            ka, kb = f"{pref}_interleaved_{suf}", f"{pref}_batched_{suf}"
            if ka in v45_jobs and kb in v45_jobs:
                per_task_mcnemar: dict[str, Any] = {}
                tasks_seen = sorted({str(r.get("task_type", "")) for r in v45_jobs[ka]})
                for t_name in tasks_seen:
                    per_task_mcnemar[t_name] = _paired_mcnemar(
                        v45_jobs[ka],
                        v45_jobs[kb],
                        filter_fn=lambda r, tn=t_name: r.get("task_type") == tn,
                        muir_pair_map=muir_pair_map,
                    )
                m_entry[suf] = {
                    "all": _paired_mcnemar(v45_jobs[ka], v45_jobs[kb], muir_pair_map=muir_pair_map),
                    "inline_interleaved": _paired_mcnemar(
                        v45_jobs[ka], v45_jobs[kb], filter_fn=muir_inline_fn, muir_pair_map=muir_pair_map
                    ),
                    "contiguous_gallery": _paired_mcnemar(
                        v45_jobs[ka], v45_jobs[kb], filter_fn=muir_gallery_fn, muir_pair_map=muir_pair_map
                    ),
                    "interleaved_summary": _job_summary(v45_jobs[ka]),
                    "batched_summary": _job_summary(v45_jobs[kb]),
                    "by_task": per_task_mcnemar,
                }
                if suf == "idx":
                    c_muir = _layer_delta_curve(v45_jobs[ka], v45_jobs[kb])
                    if c_muir:
                        stats["mechanistic_curves"][pref] = c_muir
                        m_entry["top_entropy_layers"] = sorted(c_muir, key=lambda x: x["delta_h"], reverse=True)[:6]
        if f"{pref}_interleaved_idx" in v45_jobs and f"{pref}_batched_none" in v45_jobs:
            m_entry["idx_vs_naive_batched_none"] = {
                "all": _paired_mcnemar(
                    v45_jobs[f"{pref}_interleaved_idx"], v45_jobs[f"{pref}_batched_none"], muir_pair_map=muir_pair_map
                ),
                "inline_interleaved": _paired_mcnemar(
                    v45_jobs[f"{pref}_interleaved_idx"],
                    v45_jobs[f"{pref}_batched_none"],
                    filter_fn=muir_inline_fn,
                    muir_pair_map=muir_pair_map,
                ),
                "contiguous_gallery": _paired_mcnemar(
                    v45_jobs[f"{pref}_interleaved_idx"],
                    v45_jobs[f"{pref}_batched_none"],
                    filter_fn=muir_gallery_fn,
                    muir_pair_map=muir_pair_map,
                ),
            }
        if m_entry:
            stats["study5_muirbench"][pref] = m_entry

    # Also Study 3 CoT QLoRA layer curve
    if "model_a_cot_s42_in" in v3_jobs and "model_b_cot_s42_in" in v3_jobs:
        c_cot = _layer_delta_curve(v3_jobs["model_a_cot_s42_in"], v3_jobs["model_b_cot_s42_in"])
        if c_cot:
            stats["mechanistic_curves"]["qwen3b_cot_qlora"] = c_cot

    out_json = repo_root / "runs/master_stats.json"
    out_json.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    # Generate Publication Figures (300 DPI PNG + Vector PDF)
    _generate_publication_figures(repo_root, s1_jobs, v2_jobs, v3_jobs, v45_jobs, stats)
    print(f"[MASTER ANALYSIS COMPLETE] {out_json} (total_clean_evals={total_evals})", flush=True)
    return stats


def _generate_publication_figures(
    repo_root: Path,
    s1_jobs: dict[str, list[dict[str, Any]]],
    v2_jobs: dict[str, list[dict[str, Any]]],
    v3_jobs: dict[str, list[dict[str, Any]]],
    v45_jobs: dict[str, list[dict[str, Any]]],
    stats: dict[str, Any],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.4,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig_dirs = [repo_root / "paper/figures", repo_root / "paper/latex/figures"]

    gem_paired_ids: set[str] = set()
    if "gemini35flash_cot_interleaved_idx" in v3_jobs and "gemini35flash_cot_batched_idx" in v3_jobs:
        gem_paired_ids = {r["sample_id"] for r in v3_jobs["gemini35flash_cot_interleaved_idx"]} & {
            r["sample_id"] for r in v3_jobs["gemini35flash_cot_batched_idx"]
        }

    # =========================================================================
    # FIGURE 1: Direct Readout (Study 2) vs. CoT Scratchpads (Study 3) + Frontier
    # =========================================================================
    if v2_jobs and v3_jobs:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
        ns = [3, 5, 7, 9]
        inline_set = ("svhn_arith", "visual_program")

        def _curve_by_n(
            job_map: dict[str, list[dict[str, Any]]],
            keys: list[str],
            task_filter: tuple[str, ...] = inline_set,
            allowed_ids: set[str] | None = None,
        ) -> tuple[list[float], list[float]]:
            means, sds = [], []
            for n in ns:
                vals = []
                for k in keys:
                    if k in job_map:
                        sub = [
                            1.0 if r["exact_match"] else 0.0
                            for r in job_map[k]
                            if int(r["n_images"]) == n
                            and r["task_type"] in task_filter
                            and (allowed_ids is None or r["sample_id"] in allowed_ids)
                        ]
                        if sub:
                            vals.append(sum(sub) / len(sub) * 100.0)
                means.append(statistics.mean(vals) if vals else 0.0)
                sds.append(statistics.stdev(vals) if len(vals) > 1 else 0.0)
            return means, sds

        series: list[tuple[Any, ...]] = [
            (v2_jobs, [f"model_a_s{s}_in" for s in (42, 43, 44)], "Study 2 Direct · Model A (I-Idx)", ":", "s", "#60a5fa", inline_set, None),
            (v2_jobs, [f"model_b_s{s}_in" for s in (42, 43, 44)], "Study 2 Direct · Model B (B-Idx)", ":", "^", "#fdba74", inline_set, None),
            (v3_jobs, [f"model_a_cot_s{s}_in" for s in (42, 43, 44)], "Study 3 CoT · Model A-CoT (I-Idx)", "-", "o", "#1d4ed8", inline_set, None),
            (v3_jobs, [f"model_b_cot_s{s}_in" for s in (42, 43, 44)], "Study 3 CoT · Model B-CoT (B-Idx)", "--", "D", "#ea580c", inline_set, None),
        ]
        if gem_paired_ids:
            gem_full = len(gem_paired_ids) >= 240
            gem_tfilt = inline_set if gem_full else ("svhn_arith",)
            gem_suffix = "I-Idx" if gem_full else "Interleaved (SVHN)"
            gem_b_suffix = "B-Idx" if gem_full else "Batched (SVHN)"
            series += [
                (v3_jobs, ["gemini35flash_cot_interleaved_idx"], f"Gemini 3.5 Flash CoT · {gem_suffix}", "-", "*", "#059669", gem_tfilt, gem_paired_ids),
                (v3_jobs, ["gemini35flash_cot_batched_idx"], f"Gemini 3.5 Flash CoT · {gem_b_suffix}", "--", "v", "#dc2626", gem_tfilt, gem_paired_ids),
            ]
        if "gemini35flash_cot_interleaved_none" in v3_jobs and "gemini35flash_cot_batched_none" in v3_jobs:
            series += [
                (v3_jobs, ["gemini35flash_cot_interleaved_none"], "Gemini 3.5 Flash CoT · I-None", "-.", "P", "#0d9488", inline_set, None),
                (v3_jobs, ["gemini35flash_cot_batched_none"], "Gemini 3.5 Flash CoT · B-None", ":", "X", "#9333ea", inline_set, None),
            ]

        for jmap, ks, lbl, ls, mk, col, tfilt, aid in series:
            if any(k in jmap for k in ks):
                m, sd = _curve_by_n(jmap, ks, task_filter=tfilt, allowed_ids=aid)
                ax1.errorbar(ns, m, yerr=sd, linestyle=ls, marker=mk, color=col, linewidth=1.9, capsize=3, label=lbl)

        ax1.axvspan(5.4, 9.3, color="#fef3c7", alpha=0.30, label=r"OOD Image Counts ($N_{\mathrm{img}} = 7, 9$)")
        ax1.set_title(r"(a) Breaking the $N_{\mathrm{img}} \geq 5$ Cliff (Inline Operator Tasks, $n = 160$)", pad=8)
        ax1.set_xlabel(r"Images per Prompt ($N_{\mathrm{img}}$)")
        ax1.set_ylabel("Exact-Match Accuracy (%)")
        ax1.set_xticks(ns)
        ax1.set_yticks([0, 20, 40, 60, 80, 100])
        ax1.set_ylim(-4, 105)
        ax1.grid(True, alpha=0.25)
        # Place legend cleanly below Panel A so ZERO curves or data points are covered
        ax1.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            ncol=2,
            fontsize=6.7,
            framealpha=0.95,
        )

        # Panel B: Task-Topology Dissociation in Study 3 CoT (n = 240 per arm)
        tasks_order = [
            ("svhn_arith", "SVHN Arith\n(Inline Text Ops)"),
            ("visual_program", "Visual Program\n(Inline Step Ops)"),
            ("receipt_audit", "Receipt Audit\n(Gallery + Header)"),
        ]
        x = np.arange(len(tasks_order))
        bars_spec: list[tuple[str, dict[str, list[dict[str, Any]]], list[str], str, set[str] | None]] = [
            ("Model A-CoT (I-Idx, 3 seeds)", v3_jobs, [f"model_a_cot_s{s}_in" for s in (42, 43, 44)], "#1d4ed8", None),
            ("Model B-CoT (B-Idx, 3 seeds)", v3_jobs, [f"model_b_cot_s{s}_in" for s in (42, 43, 44)], "#ea580c", None),
        ]
        if gem_paired_ids:
            bars_spec += [
                ("Gemini 3.5 Flash (I-Idx)", v3_jobs, ["gemini35flash_cot_interleaved_idx"], "#059669", gem_paired_ids),
                ("Gemini 3.5 Flash (B-Idx)", v3_jobs, ["gemini35flash_cot_batched_idx"], "#dc2626", gem_paired_ids),
            ]
        if "gemini35flash_cot_interleaved_none" in v3_jobs and "gemini35flash_cot_batched_none" in v3_jobs:
            bars_spec += [
                ("Gemini 3.5 Flash (I-None)", v3_jobs, ["gemini35flash_cot_interleaved_none"], "#0d9488", None),
                ("Gemini 3.5 Flash (B-None)", v3_jobs, ["gemini35flash_cot_batched_none"], "#9333ea", None),
            ]
        w = 0.80 / max(1, len(bars_spec))
        offsets = np.linspace(-w * (len(bars_spec) - 1) / 2, w * (len(bars_spec) - 1) / 2, len(bars_spec))
        for off, (blbl, jmap, ks, col, aid) in zip(offsets, bars_spec):
            means, sds = [], []
            for tkey, _ in tasks_order:
                per_s = []
                for k in ks:
                    if k in jmap:
                        sub = [
                            1.0 if r["exact_match"] else 0.0
                            for r in jmap[k]
                            if r["task_type"] == tkey and (aid is None or r["sample_id"] in aid)
                        ]
                        if sub:
                            per_s.append(sum(sub) / len(sub) * 100.0)
                means.append(statistics.mean(per_s) if per_s else 0.0)
                sds.append(statistics.stdev(per_s) if len(per_s) > 1 else 0.0)
            ax2.bar(x + off, means, width=w * 0.92, yerr=sds, capsize=2.3, color=col, alpha=0.92, label=blbl)

        ax2.set_title("(b) Study 3 CoT Accuracy by Task Topology (n = 240 / arm)", pad=8)
        ax2.set_xticks(x)
        ax2.set_xticklabels([lbl for _, lbl in tasks_order])
        ax2.set_ylabel("Final Answer Accuracy (%)")
        ax2.set_yticks([0, 20, 40, 60, 80, 100])
        ax2.set_ylim(0, 106)
        ax2.grid(True, axis="y", alpha=0.25)
        ax2.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            ncol=2,
            fontsize=6.9,
            framealpha=0.95,
        )

        fig.tight_layout()
        _save_dual(fig, "fig1_cot_breakthrough_and_dissociation", fig_dirs)
        plt.close(fig)

    # =========================================================================
    # FIGURE 2: Cross-Architecture 1D-RoPE vs 3D-MRoPE Layer-Entropy Localization
    # =========================================================================
    curves = stats.get("mechanistic_curves", {})
    arch_curve_specs = [
        ("qwen3b_s1", "Qwen2.5-VL-3B (36L · 3D MRoPE)", "#1d4ed8", "-"),
        ("qwen7b_s1", "Qwen2.5-VL-7B (28L · 3D MRoPE)", "#0284c7", "--"),
        ("smolvlm2_s1", "SmolVLM2-2.2B (24L · 1D RoPE + PixelShuffle)", "#059669", "-"),
        ("llava7b_s1", "LLaVA-Interleave-7B (32L · 1D RoPE + Prefix-SFT)", "#7c3aed", "-."),
    ]
    if any(k in curves for k, *_ in arch_curve_specs):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6))
        ax1.axhline(0.0, color="#64748b", linewidth=1.0, linestyle=":")
        ax1.axvspan(0.0, 0.10, color="#dbeafe", alpha=0.45, label="Band I: Early Local Fusion (0–10% depth)")
        ax1.axvspan(0.35, 0.60, color="#fce7f3", alpha=0.40, label="Band II: Mid-Network Routing (35–60% depth)")

        max_dh_s1 = 0.13
        for key, lbl, col, ls in arch_curve_specs:
            if key in curves:
                pts = curves[key]
                xs = [p["depth_norm"] for p in pts]
                ys = [p["delta_h"] for p in pts]
                if ys:
                    max_dh_s1 = max(max_dh_s1, max(ys))
                ax1.plot(xs, ys, linestyle=ls, marker="o", markersize=3.2, linewidth=1.9, color=col, label=lbl)

        ax1.set_title("(a) Entropy Compression ΔH Across Normalized Depth (1D vs. 3D RoPE)")
        ax1.set_xlabel("Normalized Decoder Depth  l / (L − 1)")
        ax1.set_ylabel("ΔH = H(Batched) − H(Interleaved)  [>0 = Sharper Inline]")
        # Give generous upper-right headroom so legend never clips Layer 20 (x=0.57, y=0.105)
        ax1.set_ylim(-0.032, max_dh_s1 + 0.048)
        ax1.grid(True, alpha=0.25)
        ax1.legend(loc="upper right", fontsize=7.0, framealpha=0.94)

        arch_labels = []
        delta_idx, delta_none, p_idx_list, p_none_list = [], [], [], []
        for key, short_lbl in [
            ("qwen3b_s1", "Qwen2.5-VL-3B\n(3D MRoPE)"),
            ("qwen7b_s1", "Qwen2.5-VL-7B\n(3D MRoPE)"),
            ("smolvlm2_s1", "SmolVLM2-2.2B\n(1D RoPE)"),
            ("llava7b_s1", "LLaVA-Interleave-7B\n(1D · Prefix-SFT)"),
        ]:
            entry = stats["study4_cross_arch"].get(key)
            if entry and "idx" in entry:
                arch_labels.append(short_lbl)
                delta_idx.append(entry["idx"]["delta_pp"])
                p_idx_list.append(entry["idx"]["p"])
                delta_none.append(entry.get("none", {}).get("delta_pp", 0.0))
                p_none_list.append(entry.get("none", {}).get("p", 1.0))

        if arch_labels:
            x = np.arange(len(arch_labels))
            w = 0.34
            ax2.axhline(0.0, color="#64748b", linewidth=1.0)
            b1 = ax2.bar(x - w / 2, delta_idx, width=w, color="#1d4ed8", label="Explicit Tags ([IMG_k] Parity)")
            b2 = ax2.bar(x + w / 2, delta_none, width=w, color="#0d9488", label="Unindexed (Pure Positional)")
            for bars, ps in ((b1, p_idx_list), (b2, p_none_list)):
                for bar, pv in zip(bars, ps):
                    h = bar.get_height()
                    ax2.annotate(
                        f"{h:+.1f}{_p_stars(pv)}",
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3 if h >= 0 else -12),
                        textcoords="offset points",
                        ha="center",
                        fontsize=7.6,
                        fontweight="bold",
                    )
            ax2.set_title("(b) Study 4 Zero-Shot Inline Gain (Interleaved − Batched, n = 190)")
            ax2.set_xticks(x)
            ax2.set_xticklabels(arch_labels, fontsize=8.2)
            ax2.set_ylabel("Accuracy Gain ΔAcc (percentage points)")
            ymin = min(min(delta_idx), min(delta_none), 0.0) - 4.2
            ymax = max(max(delta_idx), max(delta_none), 0.0) + 4.8
            ax2.set_ylim(ymin, ymax)
            ax2.grid(True, axis="y", alpha=0.25)
            ax2.legend(loc="upper right", fontsize=7.6, framealpha=0.94)

        fig.tight_layout()
        _save_dual(fig, "fig2_cross_architecture_rope_and_entropy", fig_dirs)
        plt.close(fig)

    # =========================================================================
    # FIGURE 3: Study 5 Real-World MuirBench Topological Dissociation
    # =========================================================================
    muir_stats = stats.get("study5_muirbench", {})
    model_order = [
        ("qwen3b_muir", "Qwen2.5-VL\n3B (MRoPE)"),
        ("qwen7b_muir", "Qwen2.5-VL\n7B (MRoPE)"),
        ("smolvlm2_muir", "SmolVLM2\n2.2B (1D)"),
        ("llava7b_muir", "LLaVA-Inter.\n7B (Prefix-SFT)"),
        ("gemini35flash_muir", "Gemini 3.5\nFlash (Thinking)"),
    ]
    present = [(k, lbl) for k, lbl in model_order if k in muir_stats and isinstance(muir_stats[k], dict) and "idx" in muir_stats[k]]
    if present:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7))
        x = np.arange(len(present))
        w = 0.205
        d_none_inl = [muir_stats[k].get("none", {}).get("inline_interleaved", {}).get("delta_pp", 0.0) for k, _ in present]
        p_none_inl = [muir_stats[k].get("none", {}).get("inline_interleaved", {}).get("p", 1.0) for k, _ in present]
        d_none_gal = [muir_stats[k].get("none", {}).get("contiguous_gallery", {}).get("delta_pp", 0.0) for k, _ in present]
        p_none_gal = [muir_stats[k].get("none", {}).get("contiguous_gallery", {}).get("p", 1.0) for k, _ in present]
        d_idx_inl = [muir_stats[k]["idx"]["inline_interleaved"]["delta_pp"] for k, _ in present]
        p_idx_inl = [muir_stats[k]["idx"]["inline_interleaved"]["p"] for k, _ in present]
        d_idx_gal = [muir_stats[k]["idx"]["contiguous_gallery"]["delta_pp"] for k, _ in present]
        p_idx_gal = [muir_stats[k]["idx"]["contiguous_gallery"]["p"] for k, _ in present]

        ax1.axhline(0.0, color="#64748b", linewidth=1.0)
        b_ni = ax1.bar(x - 1.5 * w, d_none_inl, width=w * 0.94, color="#0d9488", label="Untagged · Inline Tasks (n=124)")
        b_ng = ax1.bar(x - 0.5 * w, d_none_gal, width=w * 0.94, color="#99f6e4", edgecolor="#0f766e", linewidth=0.6, label="Untagged · Gallery Controls (n=116)")
        b_ii = ax1.bar(x + 0.5 * w, d_idx_inl, width=w * 0.94, color="#2563eb", label="[IMG_k] Tagged · Inline Tasks (n=124)")
        b_ig = ax1.bar(x + 1.5 * w, d_idx_gal, width=w * 0.94, color="#cbd5e1", edgecolor="#475569", linewidth=0.6, label="[IMG_k] Tagged · Gallery Controls (n=116)")

        for bars, ps in ((b_ni, p_none_inl), (b_ng, p_none_gal), (b_ii, p_idx_inl), (b_ig, p_idx_gal)):
            for bar, pv in zip(bars, ps):
                h = bar.get_height()
                ax1.annotate(
                    f"{h:+.1f}{_p_stars(pv)}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3 if h >= 0 else -11),
                    textcoords="offset points",
                    ha="center",
                    fontsize=6.1,
                    fontweight="bold",
                )
        ax1.set_title("(a) Real-World MuirBench Topological Dissociation (Interleaved − Batched)")
        ax1.set_xticks(x)
        ax1.set_xticklabels([lbl for _, lbl in present], fontsize=8.0)
        ax1.set_ylabel("Accuracy Gain ΔAcc (percentage points)")
        all_d = d_none_inl + d_none_gal + d_idx_inl + d_idx_gal
        ax1.set_ylim(min(min(all_d), 0.0) - 4.2, max(max(all_d), 0.0) + 5.6)
        ax1.grid(True, axis="y", alpha=0.25)
        ax1.legend(loc="upper right", fontsize=6.8, framealpha=0.94)

        ax2.axhline(0.0, color="#64748b", linewidth=1.0, linestyle=":")
        ax2.axvspan(0.0, 0.10, color="#dbeafe", alpha=0.45, label="Band I: Early Local Fusion (0–10% depth)")
        ax2.axvspan(0.35, 0.60, color="#fce7f3", alpha=0.40, label="Band II: Mid-Network Routing (35–60% depth)")
        max_dh_muir = 0.082
        for key, lbl, col, ls in [
            ("qwen3b_muir", "Qwen2.5-VL-3B on MuirBench (36L)", "#1d4ed8", "-"),
            ("qwen7b_muir", "Qwen2.5-VL-7B on MuirBench (28L)", "#0284c7", "--"),
            ("smolvlm2_muir", "SmolVLM2-2.2B on MuirBench (24L)", "#059669", "-"),
            ("llava7b_muir", "LLaVA-Interleave-7B on MuirBench (32L)", "#7c3aed", "-."),
        ]:
            if key in curves:
                pts = curves[key]
                ys = [p["delta_h"] for p in pts]
                if ys:
                    max_dh_muir = max(max_dh_muir, max(ys))
                ax2.plot(
                    [p["depth_norm"] for p in pts],
                    ys,
                    linestyle=ls,
                    marker="o",
                    markersize=3.2,
                    linewidth=1.9,
                    color=col,
                    label=lbl,
                )
        ax2.set_title("(b) Real-World Photo Layer-Entropy Compression on MuirBench")
        ax2.set_xlabel("Normalized Decoder Depth  l / (L − 1)")
        ax2.set_ylabel("ΔH = H(Batched) − H(Interleaved)")
        # Headroom so upper-right legend never clips Layer 32 peak (x=0.91, y=0.065)
        ax2.set_ylim(-0.033, max_dh_muir + 0.040)
        ax2.grid(True, alpha=0.25)
        ax2.legend(loc="upper right", fontsize=7.0, framealpha=0.94)

        fig.tight_layout()
        _save_dual(fig, "fig3_muirbench_realworld_dissociation", fig_dirs)
        plt.close(fig)

    # =========================================================================
    # FIGURE 4: Three-Regime Boundary Law & Cross-Domain Mechanistic Synthesis
    # =========================================================================
    if v2_jobs and v3_jobs and any(k in curves for k in ("qwen3b_s1", "qwen3b_v2_qlora", "qwen3b_cot_qlora", "qwen3b_muir")):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6))

        # Panel A: Strict apples-to-apples denominator across ALL points (All 3 Tasks, n = 240 / arm)
        regime_points: list[tuple[str, float, float, str, str]] = []
        s2_all = stats.get("study2_direct", {}).get("qlora_3seed", {}).get("all", {})
        s2_tok = stats.get("study2_direct", {}).get("mean_gen_tokens_est", 1.0)
        if s2_all.get("n_pooled"):
            regime_points.append((f"Regime II: Direct QLoRA (Model A · {s2_all['mean_a']:.1f}%)", s2_tok, s2_all["mean_a"], "#2563eb", "s"))
            regime_points.append((f"Regime II: Direct QLoRA (Model B · {s2_all['mean_b']:.1f}%)", s2_tok, s2_all["mean_b"], "#f97316", "v"))

        if "base3b_cot_interleaved_none" in v3_jobs and "base3b_cot_batched_none" in v3_jobs:
            si = _job_summary(v3_jobs["base3b_cot_interleaved_none"])
            sb = _job_summary(v3_jobs["base3b_cot_batched_none"])
            regime_points.append((f"Regime I: Zero-Shot CoT (I-None 3B · {si['acc']:.1f}%)", si["mean_gen_tokens_est"], si["acc"], "#1d4ed8", "o"))
            regime_points.append((f"Regime I: Zero-Shot CoT (B-None 3B · {sb['acc']:.1f}%)", sb["mean_gen_tokens_est"], sb["acc"], "#ea580c", "^"))

        s3_q = stats.get("study3_cot", {}).get("qlora_3seed_exact_match", {}).get("all", {})
        s3_tok = stats.get("study3_cot", {}).get("mean_gen_tokens_est", 34.5)
        if s3_q.get("n_pooled"):
            regime_points.append((f"Regime III: CoT QLoRA (Model A-CoT · {s3_q['mean_a']:.1f}%)", s3_tok, s3_q["mean_a"], "#1e40af", "D"))
            regime_points.append((f"Regime III: CoT QLoRA (Model B-CoT · {s3_q['mean_b']:.1f}%)", s3_tok, s3_q["mean_b"], "#c2410c", "P"))

        if gem_paired_ids:
            gi_rows = [r for r in v3_jobs["gemini35flash_cot_interleaved_idx"] if r["sample_id"] in gem_paired_ids]
            gb_rows = [r for r in v3_jobs["gemini35flash_cot_batched_idx"] if r["sample_id"] in gem_paired_ids]
            gi_s, gb_s = _job_summary(gi_rows), _job_summary(gb_rows)
            regime_points.append((f"Frontier CoT (Gemini 3.5 Flash I-Idx · {gi_s['acc']:.1f}%)", gi_s["mean_gen_tokens_est"], gi_s["acc"], "#059669", "*"))
            regime_points.append((f"Frontier CoT (Gemini 3.5 Flash B-Idx · {gb_s['acc']:.1f}%)", gb_s["mean_gen_tokens_est"], gb_s["acc"], "#dc2626", "X"))
        if "gemini35flash_cot_interleaved_none" in v3_jobs and "gemini35flash_cot_batched_none" in v3_jobs:
            gin_s = _job_summary(v3_jobs["gemini35flash_cot_interleaved_none"])
            gbn_s = _job_summary(v3_jobs["gemini35flash_cot_batched_none"])
            regime_points.append((f"Frontier CoT (Gemini 3.5 Flash I-None · {gin_s['acc']:.1f}%)", gin_s["mean_gen_tokens_est"], gin_s["acc"], "#0d9488", "h"))
            regime_points.append((f"Frontier CoT (Gemini 3.5 Flash B-None · {gbn_s['acc']:.1f}%)", gbn_s["mean_gen_tokens_est"], gbn_s["acc"], "#9333ea", "+"))

        for lbl, tx, ay, col, mk in regime_points:
            ax1.scatter([tx], [ay], color=col, marker=mk, s=90, zorder=4, label=lbl)

        ax1.set_xscale("log")
        ax1.set_title("(a) Three-Regime Accuracy–Token Trade-off (All 3 Tasks, n = 240)")
        ax1.set_xlabel("Estimated Generated Output Tokens (log scale)")
        ax1.set_ylabel("Exact-Match Accuracy (%)")
        ax1.set_yticks([0, 20, 40, 60, 80, 100])
        ax1.set_ylim(-3, 106)
        ax1.grid(True, which="both", alpha=0.25)
        ax1.legend(loc="upper left", fontsize=6.5, framealpha=0.94)

        # Panel B: Qwen2.5-VL-3B 36-Layer Entropy Compression Across All 4 Studies/Domains
        ax2.axhline(0.0, color="#64748b", linewidth=1.0, linestyle=":")
        ax2.axvspan(0, 3.5, color="#dbeafe", alpha=0.45, label="Band I: Layers 0–3 (0–10% depth)")
        ax2.axvspan(12.25, 21.0, color="#fce7f3", alpha=0.40, label="Band II: Layers 13–21 (35–60% depth)")
        max_dh_q3 = 0.151
        for key, lbl, col, ls in [
            ("qwen3b_s1", "Study 1 · Synthetic Diagnostic (Zero-Shot)", "#1d4ed8", "-"),
            ("qwen3b_v2_qlora", "Study 2 · Street/Receipt Direct (QLoRA)", "#0284c7", "--"),
            ("qwen3b_cot_qlora", "Study 3 · Scratchpad CoT (QLoRA)", "#7c3aed", "-."),
            ("qwen3b_muir", "Study 5 · Real-World MuirBench Photos", "#059669", "-"),
        ]:
            if key in curves:
                pts = curves[key]
                ys = [p["delta_h"] for p in pts]
                if ys:
                    max_dh_q3 = max(max_dh_q3, max(ys))
                ax2.plot(
                    [p["layer"] for p in pts],
                    ys,
                    linestyle=ls,
                    marker="o",
                    markersize=3.0,
                    linewidth=1.8,
                    color=col,
                    label=lbl,
                )
        ax2.set_title("(b) Conserved 36-Layer Band I & II Compression Across Domains")
        ax2.set_xlabel("Qwen2.5-VL-3B Decoder Layer  l ∈ [0, 35]")
        ax2.set_ylabel("ΔH = H(Batched) − H(Interleaved)")
        ax2.set_xlim(-0.8, 35.8)
        ax2.set_ylim(-0.043, max_dh_q3 + 0.032)
        ax2.grid(True, alpha=0.25)
        ax2.legend(loc="upper right", fontsize=6.9, framealpha=0.94)

        fig.tight_layout()
        _save_dual(fig, "fig4_three_regime_synthesis", fig_dirs)
        plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    run_master_analysis(repo_root)


if __name__ == "__main__":
    main()
