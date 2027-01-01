"""Master Multi-Study Statistical Aggregator, Strict Rescorer, & Publication Figure Generator.

Unifies all raw `.jsonl` evaluation logs across:
  - Study 1 (`runs/t4_massive_results/evals`, clean split `permutation_seed=None`, K=n=190)
  - Study 2 (`runs/v2_results/evals`, Direct Readout 3-seed QLoRA + 3B/7B, n=240 across K=120 twin clusters)
  - Study 3 (`runs/v3_cot_results/evals` + `frontier_evals`, CoT Scratchpad 3-seed QLoRA + 3B/7B + Gemini 3.5 Flash)
  - Study 4 (`runs/v4_v5_results/evals`, Cross-Architecture 1D-RoPE SmolVLM2-2.2B & LLaVA-Interleave-7B vs 3D-MRoPE Qwen2.5-VL-3B/7B)
  - Study 5 (`runs/v4_v5_results/evals` + `frontier_evals`, Real-World 12-Task MuirBench across 5 VLMs, n=240, K=120 pairs)
  - Study 6 / Revision Suite (`runs/v6_revision_results/evals`: Causal `batched_suffix` vs MRoPE `PosGap` interventions,
    Target-Image Attention Grounding, Oracle-Operand Text-Only Arithmetic Controls, Within-Model MuirBench CoT vs Direct
    Reasoning-Budget Study, and High-Power 3x MuirBench Expansion up to n=720)

Methodological & Statistical Rigor:
  1. Strict Validated Rescoring & Parser Sensitivity Audit (`parser_audit`): rescores every historical and new output
     with hardened `classify_prediction(..., allow_cot_fallback=False)` and audits all changed decisions vs legacy flags.
  2. Exact Tokenizer BPE Accounting: replaces character heuristics with HuggingFace `tokenizers.Tokenizer` BPE counts
     (plus Gemini API `candidates_tokens`) and documents hard `max_new_tokens` caps vs observed BPE distributions.
  3. Formal Equivalence Testing (Schuirmann TOST + 90% Cluster-Bootstrap CIs) at margins +/-3.0 pp and +/-5.0 pp.
  4. Direct Subgroup Interaction Tests (`Delta_inline - Delta_gallery`) via cluster-label permutation + task-stratified
     within-mixed-task permutation controlling for task composition.
  5. Holm-Bonferroni Step-Down Multiplicity Adjustment (`p_holm`) separating primary confirmatory vs exploratory tests.
  6. Conditional CoT Accuracy `P(Correct | Operands Exact)` paired with Oracle-Operand Text-Only controls.
  7. Target-Image Attention Share `p_{k*}`, Unnormalized Total Visual Mass, Recency Share `p_N`, and Per-Instance
     Grounding-to-Correctness Associations.
"""

from __future__ import annotations

import json
import math
import random
import re
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from core.providers.hf_probe import (
    classify_prediction,
    extract_cot_final_integer,
    extract_mcq_choice,
)
from training.analyze import bootstrap_ci, exact_mcnemar_pvalue


# =============================================================================
# 1. Exact Student-t CDF (Pure Math Regularized Incomplete Beta) for TOST
# =============================================================================
def _betacf(a: float, b: float, x: float) -> float:
    max_it = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        del_h = d * c
        h *= del_h
        if abs(del_h - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_cdf(t_val: float, df: int) -> float:
    if df <= 0:
        return 0.5
    if t_val == 0.0:
        return 0.5
    x = df / (df + t_val * t_val)
    ib = 0.5 * _betainc(0.5 * df, 0.5, x)
    return 1.0 - ib if t_val > 0 else ib


# =============================================================================
# 2. Legacy Parser (Strictly for Historical Sensitivity Audit) & BPE Tokenizer
# =============================================================================
def _legacy_classify_prediction(
    prediction: str,
    expected_answer: str,
    distractor_answers: list[str],
    *,
    answer_mode: str = "direct",
) -> tuple[bool, bool]:
    pred_clean = prediction.strip()
    exp_clean = expected_answer.strip()
    if not exp_clean:
        return False, False
    if answer_mode == "cot":
        extracted = extract_cot_final_integer(pred_clean, allow_fallback=True)
        if extracted is None:
            return False, False
        try:
            exp_norm = str(int(exp_clean))
        except ValueError:
            exp_norm = exp_clean
        if extracted == exp_norm:
            return True, False
        dist_norm = set()
        for d in distractor_answers:
            dc = str(d).strip()
            if dc:
                try:
                    dist_norm.add(str(int(dc)))
                except ValueError:
                    dist_norm.add(dc)
        dist_norm.discard(exp_norm)
        return False, (extracted in dist_norm)
    if answer_mode == "mcq":
        choice = extract_mcq_choice(pred_clean)
        if choice is None:
            return False, False
        if choice.lower() == exp_clean.lower():
            return True, False
        for d in distractor_answers:
            dc = str(d).strip()
            if dc and dc.lower() != exp_clean.lower() and choice.lower() == dc.lower():
                return False, True
        return False, False

    exact = bool(re.search(rf"(?<!\w){re.escape(exp_clean)}(?!\w)", pred_clean, re.IGNORECASE))
    if exact:
        return True, False
    for d in distractor_answers:
        dc = str(d).strip()
        if dc and dc.lower() != exp_clean.lower():
            if re.search(rf"(?<!\w){re.escape(dc)}(?!\w)", pred_clean, re.IGNORECASE):
                return False, True
    return False, False


class _BPETokenizerRegistry:
    MODEL_MAP = {
        "qwen_vl": "Qwen/Qwen2.5-VL-3B-Instruct",
        "smolvlm": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
        "llava_chatml": "llava-hf/llava-interleave-qwen-7b-hf",
    }

    def __init__(self) -> None:
        self._toks: dict[str, Any] = {}
        self._available = False
        try:
            from tokenizers import Tokenizer  # type: ignore

            for fam, mid in self.MODEL_MAP.items():
                self._toks[fam] = Tokenizer.from_pretrained(mid)
            self._available = True
        except Exception as exc:
            print(f"[WARN] HuggingFace tokenizers unavailable ({exc}); falling back to stored gen_tokens.", flush=True)

    @property
    def available(self) -> bool:
        return self._available

    def count_tokens(self, row: dict[str, Any], job_name: str = "") -> tuple[int, str]:
        if row.get("candidates_tokens") is not None and int(row["candidates_tokens"]) > 0:
            return int(row["candidates_tokens"]), "gemini_api_candidates_tokens"
        if row.get("gen_tokens") is not None and int(row["gen_tokens"]) >= 0 and not self._available:
            return int(row["gen_tokens"]), "saved_bpe_gen_tokens"

        pred = str(row.get("prediction_raw") or row.get("raw_output") or row.get("prediction") or "").strip()
        if not pred:
            return 0, "bpe_tokenizer"

        fam = str(row.get("arch_family") or "")
        low = f"{job_name} {row.get('model_id', '')} {row.get('model', '')}".lower()
        if fam not in self.MODEL_MAP:
            if "smolvlm" in low:
                fam = "smolvlm"
            elif "llava" in low:
                fam = "llava_chatml"
            else:
                fam = "qwen_vl"

        if self._available and fam in self._toks:
            return len(self._toks[fam].encode(pred, add_special_tokens=False).ids), "bpe_tokenizer"
        if row.get("gen_tokens") is not None:
            return int(row["gen_tokens"]), "saved_bpe_gen_tokens"
        return max(1, round(len(pred) / 3.6)), "char_fallback"


def _infer_hard_max_new_tokens(study_tag: str, job_name: str, rows: list[dict[str, Any]]) -> int:
    if rows and rows[0].get("max_new_tokens") is not None:
        return int(rows[0]["max_new_tokens"])
    low = job_name.lower()
    if "gemini" in low:
        return 2048
    if study_tag in ("s1", "v2"):
        return 16
    if study_tag == "v3":
        return 192
    if study_tag == "v45":
        if "_s1_" in low:
            return 24
        if "_cot_" in low:
            return 144
        if "_muir_" in low:
            return 96
    return 64


def _infer_answer_mode(study_tag: str, job_name: str, row: dict[str, Any]) -> str:
    if row.get("answer_mode"):
        return str(row["answer_mode"])
    low = job_name.lower()
    if "_muir" in low or "muir240" in low or "muir720" in low:
        return "mcq"
    if study_tag == "v3" or "_cot_" in low:
        return "cot"
    return "direct"


# =============================================================================
# 3. Dataset Metadata Cache (Distractors, Target Slots, & Counterpart Clusters)
# =============================================================================
def _load_item_metadata(repo_root: Path) -> dict[str, Any]:
    distractors_by_id: dict[str, list[str]] = {}
    muir_pair_map: dict[str, str] = {}
    s1_targets: dict[str, dict[str, Any]] = {}

    # 1. Study 2 & Study 3 shared 240 items
    v2_eval = repo_root / "runs/v2_results/dataset/eval.jsonl"
    if v2_eval.is_file():
        for ln in v2_eval.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                distractors_by_id[str(r["sample_id"])] = [str(x) for x in r.get("distractor_answers", [])]

    # 2. Study 5 MuirBench 240 items
    muir_eval = repo_root / "runs/v4_v5_results/dataset_muirbench/eval.jsonl"
    if muir_eval.is_file():
        for ln in muir_eval.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                sid = str(r["sample_id"])
                distractors_by_id[sid] = [str(x) for x in r.get("distractor_answers", [])]
                mid = str(r.get("muir_idx", sid))
                cid = str(r.get("counterpart_idx", "")).strip()
                if cid and cid.isdigit() and mid.isdigit():
                    lo, hi = sorted((int(mid), int(cid)))
                    muir_pair_map[sid] = f"muir_pair_{lo:04d}_{hi:04d}"
                else:
                    muir_pair_map[sid] = sid

    # 3. Study 6 / Revision v6_index.json (covers muir720 + s1_targets)
    v6_idx_p = repo_root / "runs/v6_revision_results/v6_index.json"
    if v6_idx_p.is_file():
        v6_idx = json.loads(v6_idx_p.read_text(encoding="utf-8"))
        muir_pair_map.update(v6_idx.get("muir_pair_map", {}))
        s1_targets.update(v6_idx.get("s1_targets", {}))

    # 4. Study 1 / Study 4 deterministic 190-item metadata cache
    s1_cache_p = repo_root / "runs/.s1_eval_meta_cache.json"
    if s1_cache_p.is_file():
        cached = json.loads(s1_cache_p.read_text(encoding="utf-8"))
        for sid, info in cached.items():
            distractors_by_id[sid] = info["distractor_answers"]
            s1_targets.setdefault(sid, info)
    else:
        from training.dataset import generate_curriculum

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            _, ep = generate_curriculum(
                td_p / "ds",
                train_samples_per_n=2,
                eval_samples_per_n=10,
                seed=42,
                data_dir=td_p / "data",
            )
            cache_obj: dict[str, Any] = {}
            for ln in ep.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    sid = str(r["sample_id"])
                    txt = "".join(
                        p.get("text", "")
                        for p in r["conversation"]["turns"][0]["parts"]
                        if p.get("type") == "text"
                    )
                    m_diff = re.search(r"between Grid (\d+) and Grid (\d+)", txt)
                    diff_pair = [int(m_diff.group(1)) - 1, int(m_diff.group(2)) - 1] if m_diff else None
                    info = {
                        "task_type": r["task_type"],
                        "n_images": r["n_images"],
                        "expected_answer": str(r["expected_answer"]),
                        "distractor_answers": [str(x) for x in r.get("distractor_answers", [])],
                        "target_slot": r.get("target_slot"),
                        "diff_pair": diff_pair,
                    }
                    cache_obj[sid] = info
                    distractors_by_id[sid] = info["distractor_answers"]
                    s1_targets.setdefault(sid, info)
            s1_cache_p.parent.mkdir(parents=True, exist_ok=True)
            s1_cache_p.write_text(json.dumps(cache_obj, indent=2) + "\n", encoding="utf-8")

    return {
        "distractors_by_id": distractors_by_id,
        "muir_pair_map": muir_pair_map,
        "s1_targets": s1_targets,
    }


def _load_and_rescore_dir(
    d: Path,
    *,
    study_tag: str,
    meta: dict[str, Any],
    bpe: _BPETokenizerRegistry,
    clean_only: bool = False,
    audit_records: list[dict[str, Any]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    if not d.is_dir():
        return out
    distractors_map = meta["distractors_by_id"]
    s1_targets = meta["s1_targets"]

    for p in sorted(d.glob("*.jsonl")):
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if clean_only:
            rows = [r for r in rows if r.get("permutation_seed") is None]
        if not rows:
            continue

        job_name = p.stem
        hard_cap = _infer_hard_max_new_tokens(study_tag, job_name, rows)
        legacy_ok = 0
        strict_ok = 0
        changed_exact = 0
        changed_swap = 0

        for r in rows:
            sid = str(r.get("sample_id", ""))
            mode = _infer_answer_mode(study_tag, job_name, r)
            pred = str(r.get("prediction_raw") or r.get("raw_output") or r.get("prediction") or "")
            exp = str(r.get("expected_answer", "")).strip()
            dists = distractors_map.get(sid)
            if dists is None:
                if mode == "mcq":
                    dists = [lt for lt in ("A", "B", "C", "D", "E") if lt != exp.upper()]
                else:
                    dists = []

            if study_tag == "v6":
                leg_exact, leg_swap = _legacy_classify_prediction(pred, exp, dists, answer_mode=mode)
            else:
                leg_exact = bool(r.get("exact_match"))
                leg_swap = bool(r.get("attribute_swap") or r.get("is_attr_swap_error"))

            str_exact, str_swap = classify_prediction(
                pred, exp, dists, answer_mode=mode, allow_cot_fallback=False
            )
            if leg_exact:
                legacy_ok += 1
            if str_exact:
                strict_ok += 1
            if leg_exact != str_exact:
                changed_exact += 1
            if leg_swap != str_swap:
                changed_swap += 1

            r["legacy_exact_match"] = leg_exact
            r["legacy_attribute_swap"] = leg_swap
            r["exact_match"] = str_exact
            r["attribute_swap"] = str_swap
            r["answer_mode"] = mode
            r["hard_max_new_tokens"] = hard_cap
            tok_cnt, tok_src = bpe.count_tokens(r, job_name=job_name)
            r["bpe_tokens"] = tok_cnt
            r["bpe_source"] = tok_src
            if r.get("target_slot") is None and sid in s1_targets:
                r["target_slot"] = s1_targets[sid].get("target_slot")
            if r.get("muir_idx") and r.get("counterpart_idx") and sid not in meta["muir_pair_map"]:
                mid, cid = str(r["muir_idx"]), str(r["counterpart_idx"]).strip()
                if cid.isdigit() and mid.isdigit():
                    lo, hi = sorted((int(mid), int(cid)))
                    meta["muir_pair_map"][sid] = f"muir_pair_{lo:04d}_{hi:04d}"

        if audit_records is not None:
            n_r = len(rows)
            audit_records.append(
                {
                    "study": study_tag,
                    "job_name": job_name,
                    "n": n_r,
                    "answer_mode": rows[0]["answer_mode"],
                    "legacy_acc": round(legacy_ok / n_r * 100.0, 2),
                    "strict_acc": round(strict_ok / n_r * 100.0, 2),
                    "acc_shift_pp": round((strict_ok - legacy_ok) / n_r * 100.0, 2),
                    "changed_exact_count": changed_exact,
                    "changed_swap_count": changed_swap,
                }
            )
        out[job_name] = rows
    return out


# =============================================================================
# 4. Cluster-Robust Inference, TOST Equivalence, Subgroup Interactions, & Holm
# =============================================================================
def _cluster_id_for_row(row: dict[str, Any], muir_pair_map: dict[str, str] | None = None) -> str:
    if row.get("twin_group_id"):
        return str(row["twin_group_id"])
    sid = str(row.get("sample_id", ""))
    if muir_pair_map and sid in muir_pair_map:
        return muir_pair_map[sid]
    return re.sub(r"_(orig|perm)$", "", sid)


def _cluster_tost(cluster_means_pp: list[float], boot_means_pp: list[float]) -> dict[str, Any]:
    """Schuirmann Two One-Sided Tests (TOST) at +/-3.0 pp and +/-5.0 pp + 90% Cluster-Bootstrap CI."""
    g = len(cluster_means_pp)
    if g < 2:
        return {
            "ci90_pp": [0.0, 0.0],
            "p_tost_3pp": 1.0,
            "p_tost_5pp": 1.0,
            "equiv_3pp": False,
            "equiv_5pp": False,
        }
    n_b = len(boot_means_pp)
    lo90 = round(boot_means_pp[max(0, int(0.05 * n_b))], 2)
    hi90 = round(boot_means_pp[min(n_b - 1, int(0.95 * n_b))], 2)

    mean_d = statistics.mean(cluster_means_pp)
    sd_d = statistics.stdev(cluster_means_pp)
    out: dict[str, Any] = {"ci90_pp": [lo90, hi90]}
    for eps, tag in ((3.0, "3pp"), (5.0, "5pp")):
        if sd_d < 1e-12:
            p_tost = 0.0 if abs(mean_d) < eps else 1.0
        else:
            se_d = sd_d / math.sqrt(g)
            t_low = (mean_d + eps) / se_d   # H01: mean <= -eps (reject if t_low >> 0)
            t_high = (eps - mean_d) / se_d  # H02: mean >= +eps (reject if t_high >> 0)
            p1 = 1.0 - _student_t_cdf(t_low, g - 1)
            p2 = 1.0 - _student_t_cdf(t_high, g - 1)
            p_tost = max(p1, p2)
        out[f"p_tost_{tag}"] = round(float(min(1.0, max(0.0, p_tost))), 6)
        out[f"equiv_{tag}"] = bool(p_tost < 0.05 and lo90 > -eps and hi90 < eps)
    return out


def _cluster_paired_inference(
    cluster_diffs: dict[str, list[float]],
    *,
    n_perm: int = 10000,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Cluster-level paired Rademacher sign-flip permutation p-value, 95%/90% cluster-bootstrap CIs, & TOST."""
    if not cluster_diffs:
        return {
            "n_clusters": 0,
            "cluster_a_better": 0,
            "cluster_b_better": 0,
            "cluster_ties": 0,
            "p_cluster_perm": 1.0,
            "delta_ci95_pp": [0.0, 0.0],
            "ci90_pp": [0.0, 0.0],
            "p_tost_3pp": 1.0,
            "p_tost_5pp": 1.0,
            "equiv_3pp": False,
            "equiv_5pp": False,
        }
    keys = sorted(cluster_diffs.keys())
    means = [sum(cluster_diffs[k]) / len(cluster_diffs[k]) for k in keys]
    g_count = len(means)

    nonzero = [d for d in means if abs(d) > 1e-12]
    a_bet = sum(1 for d in means if d > 1e-12)
    b_bet = sum(1 for d in means if d < -1e-12)
    ties = g_count - a_bet - b_bet
    k_nz = len(nonzero)

    if k_nz == 0:
        p_perm = 1.0
    elif k_nz <= 18:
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

    rng_b = random.Random(seed + 101)
    boot_means: list[float] = []
    for _ in range(n_boot):
        sample_sum = sum(means[rng_b.randrange(g_count)] for _ in range(g_count))
        boot_means.append((sample_sum / g_count) * 100.0)
    boot_means.sort()
    lo_idx = max(0, int(0.025 * n_boot))
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    tost_res = _cluster_tost([m * 100.0 for m in means], boot_means)
    return {
        "n_clusters": g_count,
        "cluster_a_better": a_bet,
        "cluster_b_better": b_bet,
        "cluster_ties": ties,
        "p_cluster_perm": round(float(p_perm), 6),
        "delta_ci95_pp": [round(boot_means[lo_idx], 2), round(boot_means[hi_idx], 2)],
        **tost_res,
    }


def _subgroup_interaction_test(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    *,
    inline_fn: Callable[[dict[str, Any]], bool],
    gallery_fn: Callable[[dict[str, Any]], bool],
    muir_pair_map: dict[str, str] | None = None,
    n_perm: int = 10000,
    n_boot: int = 2000,
    seed: int = 1337,
) -> dict[str, Any]:
    """Direct cluster-level test of H0: Delta_inline - Delta_gallery == 0 (+ task-controlled mixed-task test)."""
    ra = {r["sample_id"]: r for r in rows_a}
    rb = {r["sample_id"]: r for r in rows_b}
    common = sorted(set(ra) & set(rb))

    # Build cluster records: (cluster_id, stratum_is_inline, weight_n, sum_diff, task_type)
    inl_clusters: dict[str, list[float]] = defaultdict(list)
    gal_clusters: dict[str, list[float]] = defaultdict(list)
    cluster_task: dict[tuple[str, str], str] = {}

    for sid in common:
        row = ra[sid]
        diff = (1.0 if row.get("exact_match") else 0.0) - (1.0 if rb[sid].get("exact_match") else 0.0)
        cid = _cluster_id_for_row(row, muir_pair_map)
        t_name = str(row.get("task_type", "unknown"))
        if inline_fn(row):
            inl_clusters[cid].append(diff)
            cluster_task[("inl", cid)] = t_name
        elif gallery_fn(row):
            gal_clusters[cid].append(diff)
            cluster_task[("gal", cid)] = t_name

    if not inl_clusters or not gal_clusters:
        return {"n_inline_clusters": len(inl_clusters), "n_gallery_clusters": len(gal_clusters)}

    inl_recs = [(len(v), sum(v), cluster_task[("inl", k)]) for k, v in sorted(inl_clusters.items())]
    gal_recs = [(len(v), sum(v), cluster_task[("gal", k)]) for k, v in sorted(gal_clusters.items())]

    w_inl = sum(w for w, _, _ in inl_recs)
    w_gal = sum(w for w, _, _ in gal_recs)
    delta_inl = sum(s for _, s, _ in inl_recs) / w_inl * 100.0
    delta_gal = sum(s for _, s, _ in gal_recs) / w_gal * 100.0
    obs_diff = delta_inl - delta_gal

    # 1. Two-sample cluster-label permutation test
    pooled = [(w, s) for w, s, _ in inl_recs] + [(w, s) for w, s, _ in gal_recs]
    g_inl = len(inl_recs)
    g_tot = len(pooled)
    tot_w = w_inl + w_gal
    tot_s = sum(s for _, s in pooled)
    rng = random.Random(seed)
    idx_all = list(range(g_tot))
    extreme = 0
    for _ in range(n_perm):
        picked = rng.sample(idx_all, g_inl)
        pw_i = sum(pooled[i][0] for i in picked)
        ps_i = sum(pooled[i][1] for i in picked)
        pw_g = tot_w - pw_i
        ps_g = tot_s - ps_i
        d_perm = (ps_i / max(1, pw_i) - ps_g / max(1, pw_g)) * 100.0
        if abs(d_perm) >= abs(obs_diff) - 1e-12:
            extreme += 1
    p_inter = (extreme + 1) / (n_perm + 1)

    # 2. Stratified cluster-bootstrap 95% CI on (Delta_inline - Delta_gallery)
    rng_b = random.Random(seed + 99)
    g_gal = len(gal_recs)
    boots: list[float] = []
    for _ in range(n_boot):
        bi = [inl_recs[rng_b.randrange(g_inl)] for _ in range(g_inl)]
        bg = [gal_recs[rng_b.randrange(g_gal)] for _ in range(g_gal)]
        di = sum(s for _, s, _ in bi) / max(1, sum(w for w, _, _ in bi)) * 100.0
        dg = sum(s for _, s, _ in bg) / max(1, sum(w for w, _, _ in bg)) * 100.0
        boots.append(di - dg)
    boots.sort()
    ci95 = [round(boots[max(0, int(0.025 * n_boot))], 2), round(boots[min(n_boot - 1, int(0.975 * n_boot))], 2)]

    out: dict[str, Any] = {
        "n_inline_items": w_inl,
        "n_gallery_items": w_gal,
        "n_inline_clusters": g_inl,
        "n_gallery_clusters": g_gal,
        "delta_inline_pp": round(delta_inl, 2),
        "delta_gallery_pp": round(delta_gal, 2),
        "interaction_diff_pp": round(obs_diff, 2),
        "interaction_ci95_pp": ci95,
        "p_interaction_perm": round(float(p_inter), 6),
    }

    # 3. Within-Mixed-Task Stratified Permutation (controls strictly for task identity!)
    by_task_inl: dict[str, list[tuple[int, float]]] = defaultdict(list)
    by_task_gal: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for w, s, t in inl_recs:
        by_task_inl[t].append((w, s))
    for w, s, t in gal_recs:
        by_task_gal[t].append((w, s))
    mixed_tasks = sorted(t for t in set(by_task_inl) & set(by_task_gal) if by_task_inl[t] and by_task_gal[t])
    if mixed_tasks:
        # Harmonic-weight Mantel-Haenszel style task-stratified interaction
        def _calc_strat_stat(task_splits: dict[str, tuple[list[tuple[int, float]], list[tuple[int, float]]]]) -> float:
            num = 0.0
            den = 0.0
            for t, (ti, tg) in task_splits.items():
                wi = sum(w for w, _ in ti)
                wg = sum(w for w, _ in tg)
                if wi > 0 and wg > 0:
                    wt = (wi * wg) / (wi + wg)
                    di = sum(s for _, s in ti) / wi * 100.0
                    dg = sum(s for _, s in tg) / wg * 100.0
                    num += wt * (di - dg)
                    den += wt
            return num / max(1e-12, den)

        obs_splits = {t: (by_task_inl[t], by_task_gal[t]) for t in mixed_tasks}
        obs_mixed = _calc_strat_stat(obs_splits)
        task_pools = {t: by_task_inl[t] + by_task_gal[t] for t in mixed_tasks}
        rng_m = random.Random(seed + 777)
        ext_m = 0
        for _ in range(min(20000, n_perm)):
            perm_splits = {}
            for t in mixed_tasks:
                pool_t = task_pools[t]
                gi_t = len(by_task_inl[t])
                chosen_i = set(rng_m.sample(range(len(pool_t)), gi_t))
                perm_splits[t] = (
                    [pool_t[idx] for idx in range(len(pool_t)) if idx in chosen_i],
                    [pool_t[idx] for idx in range(len(pool_t)) if idx not in chosen_i],
                )
            if abs(_calc_strat_stat(perm_splits)) >= abs(obs_mixed) - 1e-12:
                ext_m += 1
        n_m = min(20000, n_perm)
        out["within_mixed_tasks"] = {
            "tasks": mixed_tasks,
            "n_inline_items": sum(w for t in mixed_tasks for w, _ in by_task_inl[t]),
            "n_gallery_items": sum(w for t in mixed_tasks for w, _ in by_task_gal[t]),
            "stratified_interaction_pp": round(obs_mixed, 2),
            "p_within_task_perm": round((ext_m + 1) / (n_m + 1), 6),
        }

    return out


def _holm_bonferroni(primary_tests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Step-down Holm-Bonferroni family-wise error rate adjustment across primary confirmatory hypotheses."""
    m = len(primary_tests)
    if m == 0:
        return []
    indexed = sorted(enumerate(primary_tests), key=lambda x: float(x[1]["raw_p"]))
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, item) in enumerate(indexed):
        mult = (m - rank) * float(item["raw_p"])
        running_max = max(running_max, mult)
        adjusted[orig_idx] = round(min(1.0, running_max), 6)
    out: list[dict[str, Any]] = []
    for i, item in enumerate(primary_tests):
        rec = dict(item)
        rec["p_holm"] = adjusted[i]
        rec["reject_fwer_005"] = bool(adjusted[i] < 0.05)
        out.append(rec)
    return out


# =============================================================================
# 5. Per-Job, Paired, Multi-Seed, Conditional CoT, and Attention Grounding
# =============================================================================
def _is_bare_answer(text: str) -> bool:
    t = text.strip()
    if not t:
        return True
    return bool(
        re.fullmatch(
            r"(?:(?:Final\s+)?Answer\s*[:=]\s*)?\*{0,2}\(?([+-]?\d+(?:\.\d+)?|[A-H]|Yes|No|(?:C\d+|ID)[-:]\d{4})\)?\*{0,2}\.?",
            t,
            flags=re.IGNORECASE,
        )
    )


def _job_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    vals = [1.0 if r.get("exact_match") else 0.0 for r in rows]
    mean_acc, lo, hi = bootstrap_ci(vals)
    swaps = sum(1 for r in rows if r.get("attribute_swap"))
    toks = [int(r.get("bpe_tokens", 0)) for r in rows]
    toks_sorted = sorted(toks)
    hard_cap = int(rows[0].get("hard_max_new_tokens", 0))
    tok_src = str(rows[0].get("bpe_source", "bpe_tokenizer"))
    bare_cnt = sum(1 for r in rows if _is_bare_answer(str(r.get("prediction", ""))))
    one_tok_cnt = sum(1 for t in toks if t <= 1)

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
        "hard_max_new_tokens": hard_cap,
        "token_count_source": tok_src,
        "mean_bpe_tokens": round(statistics.mean(toks), 2),
        "sd_bpe_tokens": round(statistics.stdev(toks) if len(toks) > 1 else 0.0, 2),
        "median_bpe_tokens": round(float(statistics.median(toks)), 1),
        "p95_bpe_tokens": toks_sorted[min(len(toks_sorted) - 1, int(0.95 * len(toks_sorted)))],
        "single_bpe_token_pct": round(one_tok_cnt / len(rows) * 100.0, 1),
        "bare_answer_pct": round(bare_cnt / len(rows) * 100.0, 1),
        # Backward-compatible alias mapped to exact BPE mean
        "mean_gen_tokens_est": round(statistics.mean(toks), 2),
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


def _conditional_cot_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute P(Final Correct | Operands Exact) vs P(Final Correct | Operand Error) overall, ID, and OOD."""
    out: dict[str, Any] = {}
    for lbl, fn in [
        ("all", lambda r: r.get("operand_exact_match") is not None),
        ("id_inline_n3_5", lambda r: r.get("operand_exact_match") is not None and r.get("task_type") in ("svhn_arith", "visual_program") and int(r.get("n_images", 0)) in (3, 5)),
        ("ood_inline_n7_9", lambda r: r.get("operand_exact_match") is not None and r.get("task_type") in ("svhn_arith", "visual_program") and int(r.get("n_images", 0)) in (7, 9)),
    ]:
        sub = [r for r in rows if fn(r)]
        if not sub:
            continue
        op_ok = [r for r in sub if r["operand_exact_match"]]
        op_err = [r for r in sub if not r["operand_exact_match"]]
        out[lbl] = {
            "n": len(sub),
            "n_operands_exact": len(op_ok),
            "operands_exact_pct": round(len(op_ok) / len(sub) * 100.0, 2),
            "acc_given_operands_exact_pct": round(
                sum(1 for r in op_ok if r["exact_match"]) / len(op_ok) * 100.0, 2
            )
            if op_ok
            else None,
            "acc_given_operand_error_pct": round(
                sum(1 for r in op_err if r["exact_match"]) / len(op_err) * 100.0, 2
            )
            if op_err
            else None,
        }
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
            swaps_a += sum(1 for r in jobs[ka] if (filter_fn is None or filter_fn(r)) and r.get("attribute_swap"))
            swaps_b += sum(1 for r in jobs[kb] if (filter_fn is None or filter_fn(r)) and r.get("attribute_swap"))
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
) -> list[dict[str, Any]]:
    ent_i: dict[int, list[float]] = defaultdict(list)
    ent_b: dict[int, list[float]] = defaultdict(list)
    mass_i: dict[int, list[float]] = defaultdict(list)
    mass_b: dict[int, list[float]] = defaultdict(list)
    tshare_i: dict[int, list[float]] = defaultdict(list)
    tshare_b: dict[int, list[float]] = defaultdict(list)
    recency_i: dict[int, list[float]] = defaultdict(list)
    recency_b: dict[int, list[float]] = defaultdict(list)

    for r_list, e_map, m_map, ts_map, rec_map in (
        (rows_interleaved, ent_i, mass_i, tshare_i, recency_i),
        (rows_batched, ent_b, mass_b, tshare_b, recency_b),
    ):
        for r in r_list:
            for lp in r.get("layer_profile") or []:
                li = int(lp["layer"])
                ev = float(lp["entropy"])
                if not math.isnan(ev):
                    e_map[li].append(ev)
                if lp.get("visual_mass") is not None:
                    vm = float(lp["visual_mass"])
                    if not math.isnan(vm):
                        m_map[li].append(vm)
                if lp.get("target_image_share") is not None:
                    ts = float(lp["target_image_share"])
                    if not math.isnan(ts):
                        ts_map[li].append(ts)
                im_masses = lp.get("image_masses")
                if im_masses and len(im_masses) >= 2:
                    tot_im = float(sum(im_masses))
                    if not math.isnan(tot_im) and tot_im > 1e-12:
                        rec_map[li].append(float(im_masses[-1]) / tot_im)

    common_layers = sorted(set(ent_i) & set(ent_b))
    if not common_layers:
        return []
    max_l = max(1, max(common_layers))
    out = []
    for l in common_layers:
        mi = sum(ent_i[l]) / len(ent_i[l])
        mb = sum(ent_b[l]) / len(ent_b[l])
        entry: dict[str, Any] = {
            "layer": l,
            "depth_norm": round(l / max_l, 4),
            "n_interleaved": len(ent_i[l]),
            "n_batched": len(ent_b[l]),
            "h_interleaved": round(mi, 5),
            "h_batched": round(mb, 5),
            "delta_h": round(mb - mi, 5),
        }
        if mass_i[l] and mass_b[l]:
            vmi = sum(mass_i[l]) / len(mass_i[l])
            vmb = sum(mass_b[l]) / len(mass_b[l])
            entry["visual_mass_interleaved"] = round(vmi, 5)
            entry["visual_mass_batched"] = round(vmb, 5)
        if tshare_i[l] and tshare_b[l]:
            tsi = sum(tshare_i[l]) / len(tshare_i[l])
            tsb = sum(tshare_b[l]) / len(tshare_b[l])
            entry["target_share_interleaved"] = round(tsi, 5)
            entry["target_share_batched"] = round(tsb, 5)
            entry["delta_target_share"] = round(tsi - tsb, 5)
        if recency_i[l] and recency_b[l]:
            ri = sum(recency_i[l]) / len(recency_i[l])
            rb = sum(recency_b[l]) / len(recency_b[l])
            entry["last_image_share_interleaved"] = round(ri, 5)
            entry["last_image_share_batched"] = round(rb, 5)
        out.append(entry)
    return out


def _instance_grounding_association(
    rows_interleaved: list[dict[str, Any]],
    rows_batched: list[dict[str, Any]],
) -> dict[str, Any]:
    """Per-instance relationship between entropy/target-share change and correctness change."""
    ri = {r["sample_id"]: r for r in rows_interleaved if r.get("layer_profile")}
    rb = {r["sample_id"]: r for r in rows_batched if r.get("layer_profile")}
    common = sorted(set(ri) & set(rb))
    if not common:
        return {"n_probed_pairs": 0}

    dh_by_outcome: dict[str, list[float]] = {"i_only": [], "tie": [], "b_only": []}
    dts_by_outcome: dict[str, list[float]] = {"i_only": [], "tie": [], "b_only": []}
    dy_list: list[float] = []
    dh_list: list[float] = []
    dy_ts_list: list[float] = []
    dts_list: list[float] = []

    for sid in common:
        a, b = ri[sid], rb[sid]
        yi = 1.0 if a.get("exact_match") else 0.0
        yb = 1.0 if b.get("exact_match") else 0.0
        dy = yi - yb
        hi = statistics.mean(float(lp["entropy"]) for lp in a["layer_profile"])
        hb = statistics.mean(float(lp["entropy"]) for lp in b["layer_profile"])
        dh = hb - hi
        bucket = "i_only" if dy > 0 else ("b_only" if dy < 0 else "tie")
        dh_by_outcome[bucket].append(dh)
        dy_list.append(dy)
        dh_list.append(dh)

        tsi_vals = [float(lp["target_image_share"]) for lp in a["layer_profile"] if lp.get("target_image_share") is not None]
        tsb_vals = [float(lp["target_image_share"]) for lp in b["layer_profile"] if lp.get("target_image_share") is not None]
        if tsi_vals and tsb_vals:
            dts = statistics.mean(tsi_vals) - statistics.mean(tsb_vals)
            dts_by_outcome[bucket].append(dts)
            dy_ts_list.append(dy)
            dts_list.append(dts)

    def _corr(xs: list[float], ys: list[float]) -> float | None:
        if len(xs) < 3:
            return None
        sx, sy = statistics.stdev(xs), statistics.stdev(ys)
        if sx < 1e-12 or sy < 1e-12:
            return 0.0
        mx, my = statistics.mean(xs), statistics.mean(ys)
        cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (len(xs) - 1)
        return round(cov / (sx * sy), 4)

    return {
        "n_probed_pairs": len(common),
        "n_target_grounding_pairs": len(dts_list),
        "mean_delta_h_by_outcome": {
            k: round(statistics.mean(v), 5) if v else None for k, v in dh_by_outcome.items()
        },
        "mean_delta_target_share_by_outcome": {
            k: round(statistics.mean(v), 5) if v else None for k, v in dts_by_outcome.items()
        },
        "outcome_counts": {k: len(v) for k, v in dh_by_outcome.items()},
        "corr_delta_h_vs_delta_y": _corr(dh_list, dy_list),
        "corr_delta_target_share_vs_delta_y": _corr(dts_list, dy_ts_list),
    }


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


# =============================================================================
# 6. Master Aggregator Entry Point
# =============================================================================
def run_master_analysis(repo_root: Path) -> dict[str, Any]:
    meta = _load_item_metadata(repo_root)
    bpe = _BPETokenizerRegistry()
    audit_records: list[dict[str, Any]] = []

    s1_jobs = _load_and_rescore_dir(
        repo_root / "runs/t4_massive_results/evals",
        study_tag="s1",
        meta=meta,
        bpe=bpe,
        clean_only=True,
        audit_records=audit_records,
    )
    v2_jobs = _load_and_rescore_dir(
        repo_root / "runs/v2_results/evals",
        study_tag="v2",
        meta=meta,
        bpe=bpe,
        audit_records=audit_records,
    )
    v3_jobs = {
        **_load_and_rescore_dir(
            repo_root / "runs/v3_cot_results/evals",
            study_tag="v3",
            meta=meta,
            bpe=bpe,
            audit_records=audit_records,
        ),
        **_load_and_rescore_dir(
            repo_root / "runs/v3_cot_results/frontier_evals",
            study_tag="v3",
            meta=meta,
            bpe=bpe,
            audit_records=audit_records,
        ),
    }
    v45_jobs = {
        **_load_and_rescore_dir(
            repo_root / "runs/v4_v5_results/evals",
            study_tag="v45",
            meta=meta,
            bpe=bpe,
            audit_records=audit_records,
        ),
        **_load_and_rescore_dir(
            repo_root / "runs/v4_v5_results/frontier_evals",
            study_tag="v45",
            meta=meta,
            bpe=bpe,
            audit_records=audit_records,
        ),
    }
    v6_jobs = _load_and_rescore_dir(
        repo_root / "runs/v6_revision_results/evals",
        study_tag="v6",
        meta=meta,
        bpe=bpe,
        audit_records=audit_records,
    )
    muir_pair_map = meta["muir_pair_map"]

    hist_evals = (
        sum(len(v) for v in s1_jobs.values())
        + sum(len(v) for v in v2_jobs.values())
        + sum(len(v) for v in v3_jobs.values())
        + sum(len(v) for v in v45_jobs.values())
    )
    v6_evals = sum(len(v) for v in v6_jobs.values())
    total_evals = hist_evals + v6_evals

    hist_audit = [a for a in audit_records if a["study"] != "v6"]
    stats: dict[str, Any] = {
        "total_clean_evaluations": total_evals,
        "historical_core_evaluations": hist_evals,
        "v6_revision_evaluations": v6_evals,
        "independent_problem_counts": {
            "study1_and_study4_diagnostic_items": 190,
            "study2_and_study3_base_clusters": 120,
            "study2_and_study3_counterbalanced_items": 240,
            "study5_muirbench240_counterbalanced_pairs": 120,
            "study5_muirbench240_items": 240,
            "study6_muirbench_expanded_items": len(next((v6_jobs[k] for k in v6_jobs if k.startswith("muir720_")), [])),
        },
        "sample_counts_by_study": {
            "study1_clean": sum(len(v) for v in s1_jobs.values()),
            "study2_direct": sum(len(v) for v in v2_jobs.values()),
            "study3_cot": sum(len(v) for v in v3_jobs.values()),
            "study4_5_cross_and_muir": sum(len(v) for v in v45_jobs.values()),
            "study6_revision_suite": v6_evals,
        },
        "job_counts": {
            "study1": len(s1_jobs),
            "study2_direct": len(v2_jobs),
            "study3_cot": len(v3_jobs),
            "study4_5_cross_and_muir": len(v45_jobs),
            "study6_revision_suite": len(v6_jobs),
            "total_runs": len(s1_jobs) + len(v2_jobs) + len(v3_jobs) + len(v45_jobs) + len(v6_jobs),
        },
        "parser_audit": {
            "historical_total_evals": sum(a["n"] for a in hist_audit),
            "historical_changed_exact_total": sum(a["changed_exact_count"] for a in hist_audit),
            "historical_changed_exact_pct": round(
                sum(a["changed_exact_count"] for a in hist_audit) / max(1, sum(a["n"] for a in hist_audit)) * 100.0, 3
            ),
            "by_study": {
                st: {
                    "evals": sum(a["n"] for a in hist_audit if a["study"] == st),
                    "changed_exact": sum(a["changed_exact_count"] for a in hist_audit if a["study"] == st),
                    "changed_swap": sum(a["changed_swap_count"] for a in hist_audit if a["study"] == st),
                }
                for st in ("s1", "v2", "v3", "v45")
            },
            "notable_jobs": [a for a in hist_audit if a["changed_exact_count"] > 0],
        },
        "study1": {},
        "study2_direct": {},
        "study3_cot": {},
        "study4_cross_arch": {},
        "study5_muirbench": {},
        "study6_revision": {
            "exp_a_causal_and_posgap": {},
            "exp_b_target_grounding": {},
            "exp_c_oracle_arithmetic": {},
            "exp_d_within_model_reasoning_budget": {},
            "exp_e_muirbench_expanded": {},
        },
        "subgroup_interactions": {},
        "multiplicity_primary_family": [],
        "mechanistic_curves": {},
    }

    primary_tests: list[dict[str, Any]] = []

    # --- Study 1 Clean Summary ---
    s1_comp_fn = lambda r: r.get("task_type") in ("arith_chain", "visual_diff")
    s1_arith_fn = lambda r: r.get("task_type") == "arith_chain"
    if "base_interleaved_idx" in s1_jobs and "base_batched_idx" in s1_jobs:
        res_s1_idx = _paired_mcnemar(s1_jobs["base_interleaved_idx"], s1_jobs["base_batched_idx"])
        stats["study1"]["base_idx"] = res_s1_idx
        stats["study1"]["base_interleaved_idx_summary"] = _job_summary(s1_jobs["base_interleaved_idx"])
        stats["study1"]["base_batched_idx_summary"] = _job_summary(s1_jobs["base_batched_idx"])
        primary_tests.append({"id": "S1_qwen3b_zeroshot_idx", "desc": "Study 1 Qwen2.5-VL-3B I-Idx vs B-Idx (K=190)", "delta_pp": res_s1_idx["delta_pp"], "raw_p": res_s1_idx["p"]})
    if "base_interleaved_none" in s1_jobs and "base_batched_none" in s1_jobs:
        res_s1_none = _paired_mcnemar(s1_jobs["base_interleaved_none"], s1_jobs["base_batched_none"])
        stats["study1"]["base_none"] = res_s1_none
        primary_tests.append({"id": "S1_qwen3b_zeroshot_none", "desc": "Study 1 Qwen2.5-VL-3B I-None vs B-None (K=190)", "delta_pp": res_s1_none["delta_pp"], "raw_p": res_s1_none["p"]})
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
        s2_q = {
            "all": _pooled_multiseed_mcnemar(v2_jobs, "model_a_s{s}_in", "model_b_s{s}_in"),
            "inline_ops": _pooled_multiseed_mcnemar(v2_jobs, "model_a_s{s}_in", "model_b_s{s}_in", filter_fn=inline_fn),
            "svhn_arith": _pooled_multiseed_mcnemar(v2_jobs, "model_a_s{s}_in", "model_b_s{s}_in", filter_fn=svhn_fn),
            "visual_program": _pooled_multiseed_mcnemar(v2_jobs, "model_a_s{s}_in", "model_b_s{s}_in", filter_fn=prog_fn),
            "receipt_audit": _pooled_multiseed_mcnemar(v2_jobs, "model_a_s{s}_in", "model_b_s{s}_in", filter_fn=rcpt_fn),
            "transfer_all": _pooled_multiseed_mcnemar(v2_jobs, "model_a_s{s}_xfer", "model_b_s{s}_xfer"),
        }
        stats["study2_direct"]["qlora_3seed"] = s2_q
        if s2_q["inline_ops"].get("n_clusters"):
            primary_tests.append({"id": "S2_qlora_direct_inline_ops", "desc": "Study 2 Direct QLoRA Inline Ops (K=80)", "delta_pp": s2_q["inline_ops"]["delta_pp"], "raw_p": s2_q["inline_ops"]["p_cluster_perm"]})
        # Pooled 3-seed interaction test on Study 2 (inline_ops vs receipt_audit)
        s2_a_pool = [dict(r, sample_id=f"s{s}_{r['sample_id']}") for s in (42, 43, 44) for r in v2_jobs.get(f"model_a_s{s}_in", [])]
        s2_b_pool = [dict(r, sample_id=f"s{s}_{r['sample_id']}") for s in (42, 43, 44) for r in v2_jobs.get(f"model_b_s{s}_in", [])]
        for r in s2_a_pool + s2_b_pool:
            r["twin_group_id"] = re.sub(r"^s\d+_", "", re.sub(r"_(orig|perm)$", "", r["sample_id"]))
        if s2_a_pool and s2_b_pool:
            stats["subgroup_interactions"]["study2_qlora_inline_vs_receipt"] = _subgroup_interaction_test(
                s2_a_pool, s2_b_pool, inline_fn=inline_fn, gallery_fn=rcpt_fn
            )

        v2_rows_all = [r for s in (42, 43, 44) for k in (f"model_a_s{s}_in", f"model_b_s{s}_in") for r in v2_jobs.get(k, [])]
        if v2_rows_all:
            stats["study2_direct"]["token_accounting"] = _job_summary(v2_rows_all)
            stats["study2_direct"]["mean_gen_tokens_est"] = stats["study2_direct"]["token_accounting"]["mean_bpe_tokens"]
        for zb_k in sorted(k for k in v2_jobs if k.startswith("base")):
            stats["study2_direct"][f"{zb_k}_summary"] = _job_summary(v2_jobs[zb_k])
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

    # Conditional accuracy given exact operands on Study 3 QLoRA & Frontier
    a_cot_rows = [r for s in (42, 43, 44) for r in v3_jobs.get(f"model_a_cot_s{s}_in", [])]
    b_cot_rows = [r for s in (42, 43, 44) for r in v3_jobs.get(f"model_b_cot_s{s}_in", [])]
    stats["study3_cot"]["conditional_accuracy_given_operands"] = {
        "model_a_cot_3seed": _conditional_cot_breakdown(a_cot_rows),
        "model_b_cot_3seed": _conditional_cot_breakdown(b_cot_rows),
    }

    # Test-time layout main effect on receipt_audit across all 6 CoT QLoRA models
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
        rcpt_inf = _cluster_paired_inference(rcpt_cluster_diffs)
        stats["study3_cot"]["receipt_test_layout_main_effect_480"] = {
            "n_pairs": 480,
            "interleaved_test_correct": rcpt_inter_tot,
            "batched_test_correct": rcpt_batch_tot,
            "interleaved_test_acc": round(rcpt_inter_tot / 480 * 100.0, 2),
            "batched_test_acc": round(rcpt_batch_tot / 480 * 100.0, 2),
            "interleaved_only": rcpt_ao,
            "batched_only": rcpt_bo,
            "p": exact_mcnemar_pvalue(rcpt_ao, rcpt_bo),
            **rcpt_inf,
        }
        primary_tests.append({
            "id": "S3_cot_receipt_test_layout",
            "desc": "Study 3 CoT Receipt Test-Layout Binding (K=40, 480 pairs)",
            "delta_pp": round((rcpt_inter_tot - rcpt_batch_tot) / 480 * 100.0, 2),
            "raw_p": rcpt_inf["p_cluster_perm"],
        })

    if a_cot_rows or b_cot_rows:
        stats["study3_cot"]["token_accounting"] = _job_summary(a_cot_rows + b_cot_rows)
        stats["study3_cot"]["mean_gen_tokens_est"] = stats["study3_cot"]["token_accounting"]["mean_bpe_tokens"]

    for pref in ("base3b_cot", "base7b_cot", "gemini35flash_cot"):
        for suf in ("idx", "none"):
            ka, kb = f"{pref}_interleaved_{suf}", f"{pref}_batched_{suf}"
            if ka in v3_jobs:
                stats["study3_cot"][f"{ka}_summary"] = _job_summary(v3_jobs[ka])
            if kb in v3_jobs:
                stats["study3_cot"][f"{kb}_summary"] = _job_summary(v3_jobs[kb])
            if ka in v3_jobs and kb in v3_jobs:
                paired_obj = {
                    "all": _paired_mcnemar(v3_jobs[ka], v3_jobs[kb]),
                    "inline_ops": _paired_mcnemar(v3_jobs[ka], v3_jobs[kb], filter_fn=inline_fn),
                    "svhn_arith": _paired_mcnemar(v3_jobs[ka], v3_jobs[kb], filter_fn=svhn_fn),
                    "visual_program": _paired_mcnemar(v3_jobs[ka], v3_jobs[kb], filter_fn=prog_fn),
                    "receipt_audit": _paired_mcnemar(v3_jobs[ka], v3_jobs[kb], filter_fn=rcpt_fn),
                    "operand_exact_all": _paired_mcnemar(v3_jobs[ka], v3_jobs[kb], metric="operand_exact_match"),
                }
                stats["study3_cot"][f"{pref}_{suf}_paired"] = paired_obj
                if pref == "base3b_cot" and suf == "none":
                    primary_tests.append({
                        "id": "S3_base3b_cot_none",
                        "desc": "Study 3 Zero-Shot Qwen2.5-VL-3B CoT I-None vs B-None (K=120)",
                        "delta_pp": paired_obj["all"]["delta_pp"],
                        "raw_p": paired_obj["all"]["p_cluster_perm"],
                    })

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

    # --- Study 4 Cross-Architecture S1 Diagnostic & 4-Model Layer Curves ---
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
            # Also report exact matched accuracy on the probed subset (e.g., N in {2,4} for LLaVA-Interleave-7B!)
            probed_ids = {r["sample_id"] for r in ri_idx if r.get("layer_profile")} & {
                r["sample_id"] for r in rb_idx if r.get("layer_profile")
            }
            if probed_ids and len(probed_ids) < len(ri_idx):
                entry["idx_probed_subset"] = _paired_mcnemar(
                    ri_idx, rb_idx, filter_fn=lambda r, pids=probed_ids: r["sample_id"] in pids
                )
            entry["interleaved_idx_summary"] = _job_summary(ri_idx)
            entry["batched_idx_summary"] = _job_summary(rb_idx)
            entry["instance_entropy_association"] = _instance_grounding_association(ri_idx, rb_idx)
            curve = _layer_delta_curve(ri_idx, rb_idx)
            if curve:
                stats["mechanistic_curves"][label] = curve
                entry["top_entropy_layers"] = sorted(curve, key=lambda x: x["delta_h"], reverse=True)[:6]
                entry["lowest_entropy_layers"] = sorted(curve, key=lambda x: x["delta_h"])[:4]
                entry["mean_visual_mass_interleaved"] = round(
                    statistics.mean(p["visual_mass_interleaved"] for p in curve if "visual_mass_interleaved" in p), 4
                )
                entry["mean_visual_mass_batched"] = round(
                    statistics.mean(p["visual_mass_batched"] for p in curve if "visual_mass_batched" in p), 4
                )
        if ri_none and rb_none:
            entry["none"] = _paired_mcnemar(ri_none, rb_none)
            entry["interleaved_none_summary"] = _job_summary(ri_none)
            entry["batched_none_summary"] = _job_summary(rb_none)
        if ri_idx and rb_none:
            entry["idx_vs_naive_prefix_hoist"] = _paired_mcnemar(ri_idx, rb_none)
        if entry:
            stats["study4_cross_arch"][label] = entry

    # --- Study 5 Real-World MuirBench (n=240, Direct Subgroup Interactions & TOST) ---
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
                inter_test = _subgroup_interaction_test(
                    v45_jobs[ka],
                    v45_jobs[kb],
                    inline_fn=muir_inline_fn,
                    gallery_fn=muir_gallery_fn,
                    muir_pair_map=muir_pair_map,
                )
                stats["subgroup_interactions"][f"{pref}_{suf}_240"] = inter_test
                inl_res = _paired_mcnemar(
                    v45_jobs[ka], v45_jobs[kb], filter_fn=muir_inline_fn, muir_pair_map=muir_pair_map
                )
                m_entry[suf] = {
                    "all": _paired_mcnemar(v45_jobs[ka], v45_jobs[kb], muir_pair_map=muir_pair_map),
                    "inline_interleaved": inl_res,
                    "contiguous_gallery": _paired_mcnemar(
                        v45_jobs[ka], v45_jobs[kb], filter_fn=muir_gallery_fn, muir_pair_map=muir_pair_map
                    ),
                    "interaction_inline_minus_gallery": inter_test,
                    "interleaved_summary": _job_summary(v45_jobs[ka]),
                    "batched_summary": _job_summary(v45_jobs[kb]),
                    "by_task": per_task_mcnemar,
                }
                if pref in ("qwen3b_muir", "llava7b_muir") and suf == "none":
                    primary_tests.append({
                        "id": f"S5_{pref}_inline_none",
                        "desc": f"Study 5 {pref} Inline Tasks Untagged (K=62)",
                        "delta_pp": inl_res["delta_pp"],
                        "raw_p": inl_res["p_cluster_perm"],
                    })
                if suf == "idx":
                    c_muir = _layer_delta_curve(v45_jobs[ka], v45_jobs[kb])
                    if c_muir:
                        stats["mechanistic_curves"][pref] = c_muir
                        m_entry["top_entropy_layers"] = sorted(c_muir, key=lambda x: x["delta_h"], reverse=True)[:6]
        if m_entry:
            stats["study5_muirbench"][pref] = m_entry

    if "model_a_cot_s42_in" in v3_jobs and "model_b_cot_s42_in" in v3_jobs:
        c_cot = _layer_delta_curve(v3_jobs["model_a_cot_s42_in"], v3_jobs["model_b_cot_s42_in"])
        if c_cot:
            stats["mechanistic_curves"]["qwen3b_cot_qlora"] = c_cot

    # =========================================================================
    # 7. Study 6 / Revision Suite Aggregation (`v6_jobs`, when available)
    # =========================================================================
    if v6_jobs:
        # Exp A & B: Causal Flow (`batched_suffix`), MRoPE `PosGap`, & Target-Image Grounding
        exp_a = stats["study6_revision"]["exp_a_causal_and_posgap"]
        for jn in (
            "s1_qwen3b_interleaved_idx",
            "s1_qwen3b_posgap256_idx",
            "s1_qwen3b_posgap1024_idx",
            "s1_qwen3b_batched_prefix_idx",
            "s1_qwen3b_batched_suffix_idx",
            "s1_qwen3b_interleaved_none",
            "s1_qwen3b_batched_prefix_none",
            "s1_qwen3b_batched_suffix_none",
        ):
            if jn in v6_jobs:
                exp_a[f"{jn}_summary"] = _job_summary(v6_jobs[jn])

        exp_a_pairs = [
            ("total_serialization_I_vs_Bpre_idx", "s1_qwen3b_interleaved_idx", "s1_qwen3b_batched_prefix_idx"),
            ("pure_rotary_I_vs_posgap256_idx", "s1_qwen3b_interleaved_idx", "s1_qwen3b_posgap256_idx"),
            ("pure_rotary_I_vs_posgap1024_idx", "s1_qwen3b_interleaved_idx", "s1_qwen3b_posgap1024_idx"),
            ("causal_flow_Bsuf_vs_Bpre_idx", "s1_qwen3b_batched_suffix_idx", "s1_qwen3b_batched_prefix_idx"),
            ("inline_colocation_I_vs_Bsuf_idx", "s1_qwen3b_interleaved_idx", "s1_qwen3b_batched_suffix_idx"),
            ("causal_flow_Bsuf_vs_Bpre_none", "s1_qwen3b_batched_suffix_none", "s1_qwen3b_batched_prefix_none"),
            ("inline_colocation_I_vs_Bsuf_none", "s1_qwen3b_interleaved_none", "s1_qwen3b_batched_suffix_none"),
        ]
        for p_lbl, ka, kb in exp_a_pairs:
            if ka in v6_jobs and kb in v6_jobs:
                exp_a[p_lbl] = _paired_mcnemar(v6_jobs[ka], v6_jobs[kb])
                if p_lbl in ("pure_rotary_I_vs_posgap1024_idx", "causal_flow_Bsuf_vs_Bpre_idx"):
                    primary_tests.append({
                        "id": f"S6_{p_lbl}",
                        "desc": f"Revision Exp A {p_lbl} (K=190)",
                        "delta_pp": exp_a[p_lbl]["delta_pp"],
                        "raw_p": exp_a[p_lbl]["p"],
                    })

        # Exp B: Target-Image Grounding Curves & Per-Instance Grounding Associations
        exp_b = stats["study6_revision"]["exp_b_target_grounding"]
        grounding_pairs = [
            ("qwen3b_I_vs_Bpre_idx", "s1_qwen3b_interleaved_idx", "s1_qwen3b_batched_prefix_idx"),
            ("qwen3b_I_vs_posgap1024_idx", "s1_qwen3b_interleaved_idx", "s1_qwen3b_posgap1024_idx"),
            ("qwen3b_I_vs_Bsuf_idx", "s1_qwen3b_interleaved_idx", "s1_qwen3b_batched_suffix_idx"),
            ("qwen3b_I_vs_Bpre_none", "s1_qwen3b_interleaved_none", "s1_qwen3b_batched_prefix_none"),
            ("smolvlm2_I_vs_Bpre_idx", "s1_smolvlm2_interleaved_idx", "s1_smolvlm2_batched_prefix_idx"),
            ("smolvlm2_Bsuf_vs_Bpre_idx", "s1_smolvlm2_batched_suffix_idx", "s1_smolvlm2_batched_prefix_idx"),
            ("llava7b_n24_I_vs_Bpre_idx", "s1_llava7b_n24_interleaved_idx", "s1_llava7b_n24_batched_prefix_idx"),
        ]
        for g_lbl, ka, kb in grounding_pairs:
            if ka in v6_jobs and kb in v6_jobs:
                curve = _layer_delta_curve(v6_jobs[ka], v6_jobs[kb])
                stats["mechanistic_curves"][f"v6_{g_lbl}"] = curve
                ts_i = [p["target_share_interleaved"] for p in curve if "target_share_interleaved" in p]
                ts_b = [p["target_share_batched"] for p in curve if "target_share_batched" in p]
                rec_i = [p["last_image_share_interleaved"] for p in curve if "last_image_share_interleaved" in p]
                rec_b = [p["last_image_share_batched"] for p in curve if "last_image_share_batched" in p]
                vm_i = [p["visual_mass_interleaved"] for p in curve if "visual_mass_interleaved" in p]
                vm_b = [p["visual_mass_batched"] for p in curve if "visual_mass_batched" in p]
                exp_b[g_lbl] = {
                    "paired_accuracy": _paired_mcnemar(v6_jobs[ka], v6_jobs[kb]),
                    "mean_target_share_a": round(statistics.mean(ts_i), 4) if ts_i else None,
                    "mean_target_share_b": round(statistics.mean(ts_b), 4) if ts_b else None,
                    "peak_delta_target_share": max((p.get("delta_target_share", -9.0) for p in curve), default=None),
                    "mean_last_image_share_a": round(statistics.mean(rec_i), 4) if rec_i else None,
                    "mean_last_image_share_b": round(statistics.mean(rec_b), 4) if rec_b else None,
                    "mean_visual_mass_a": round(statistics.mean(vm_i), 4) if vm_i else None,
                    "mean_visual_mass_b": round(statistics.mean(vm_b), 4) if vm_b else None,
                    "instance_association": _instance_grounding_association(v6_jobs[ka], v6_jobs[kb]),
                }

        # Exp C: Oracle-Operand Text-Only Arithmetic Control
        exp_c = stats["study6_revision"]["exp_c_oracle_arithmetic"]
        for m_tag in ("qwen3b", "qwen7b"):
            for mode_tag in ("cot", "direct"):
                ka = f"oracle_{m_tag}_{mode_tag}_interleaved_idx"
                kb = f"oracle_{m_tag}_{mode_tag}_batched_idx"
                if ka in v6_jobs:
                    exp_c[f"{ka}_summary"] = _job_summary(v6_jobs[ka])
                    exp_c[f"{ka}_inline_ops_by_n"] = {
                        str(n_v): round(
                            sum(1 for r in v6_jobs[ka] if inline_fn(r) and r["sample_id"].find(f"_n{n_v}_") != -1 and r["exact_match"])
                            / max(1, sum(1 for r in v6_jobs[ka] if inline_fn(r) and r["sample_id"].find(f"_n{n_v}_") != -1))
                            * 100.0,
                            2,
                        )
                        for n_v in (3, 5, 7, 9)
                    }
                if kb in v6_jobs:
                    exp_c[f"{kb}_summary"] = _job_summary(v6_jobs[kb])
                if ka in v6_jobs and kb in v6_jobs:
                    exp_c[f"{m_tag}_{mode_tag}_paired"] = {
                        "all": _paired_mcnemar(v6_jobs[ka], v6_jobs[kb]),
                        "inline_ops": _paired_mcnemar(v6_jobs[ka], v6_jobs[kb], filter_fn=inline_fn),
                    }

        # Exp D: Within-Model Reasoning-Budget Study on MuirBench (n=240, Direct vs CoT on identical T4 hardware)
        exp_d = stats["study6_revision"]["exp_d_within_model_reasoning_budget"]
        for m_tag in ("qwen3b", "qwen7b"):
            for mode_tag in ("direct", "cot"):
                for suf in ("idx", "none"):
                    ka = f"muir240_{mode_tag}_{m_tag}_interleaved_{suf}"
                    kb = f"muir240_{mode_tag}_{m_tag}_batched_{suf}"
                    if ka in v6_jobs and kb in v6_jobs:
                        exp_d[f"{m_tag}_{mode_tag}_{suf}"] = {
                            "all": _paired_mcnemar(v6_jobs[ka], v6_jobs[kb], muir_pair_map=muir_pair_map),
                            "inline_interleaved": _paired_mcnemar(
                                v6_jobs[ka], v6_jobs[kb], filter_fn=muir_inline_fn, muir_pair_map=muir_pair_map
                            ),
                            "contiguous_gallery": _paired_mcnemar(
                                v6_jobs[ka], v6_jobs[kb], filter_fn=muir_gallery_fn, muir_pair_map=muir_pair_map
                            ),
                            "interleaved_summary": _job_summary(v6_jobs[ka]),
                            "batched_summary": _job_summary(v6_jobs[kb]),
                        }

        # Exp E: High-Power MuirBench Natural-Image Expansion (up to n=720)
        exp_e = stats["study6_revision"]["exp_e_muirbench_expanded"]
        any_m720 = next((v6_jobs[k] for k in sorted(v6_jobs) if k.startswith("muir720_")), None)
        if any_m720:
            topo720: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "inline_interleaved": 0, "contiguous_gallery": 0})
            for r in any_m720:
                t = str(r.get("task_type", "unknown"))
                tp = str(r.get("prompt_topology", "unknown"))
                topo720[t]["n"] += 1
                if tp in topo720[t]:
                    topo720[t][tp] += 1
            exp_e["task_topology_composition"] = dict(sorted(topo720.items()))

        for m_tag in ("qwen3b", "qwen7b", "smolvlm2"):
            m_obj: dict[str, Any] = {}
            for suf in ("idx", "none"):
                ka = f"muir720_{m_tag}_interleaved_{suf}"
                kb = f"muir720_{m_tag}_batched_{suf}"
                if ka in v6_jobs and kb in v6_jobs:
                    inter720 = _subgroup_interaction_test(
                        v6_jobs[ka],
                        v6_jobs[kb],
                        inline_fn=muir_inline_fn,
                        gallery_fn=muir_gallery_fn,
                        muir_pair_map=muir_pair_map,
                    )
                    stats["subgroup_interactions"][f"muir720_{m_tag}_{suf}"] = inter720
                    inl720 = _paired_mcnemar(
                        v6_jobs[ka], v6_jobs[kb], filter_fn=muir_inline_fn, muir_pair_map=muir_pair_map
                    )
                    m_obj[suf] = {
                        "all": _paired_mcnemar(v6_jobs[ka], v6_jobs[kb], muir_pair_map=muir_pair_map),
                        "inline_interleaved": inl720,
                        "contiguous_gallery": _paired_mcnemar(
                            v6_jobs[ka], v6_jobs[kb], filter_fn=muir_gallery_fn, muir_pair_map=muir_pair_map
                        ),
                        "interaction_inline_minus_gallery": inter720,
                        "interleaved_summary": _job_summary(v6_jobs[ka]),
                        "batched_summary": _job_summary(v6_jobs[kb]),
                    }
                    if m_tag in ("qwen3b", "qwen7b"):
                        primary_tests.append({
                            "id": f"S6_muir720_{m_tag}_inline_{suf}",
                            "desc": f"Expanded MuirBench {m_tag} Inline Tasks ({suf})",
                            "delta_pp": inl720["delta_pp"],
                            "raw_p": inl720["p_cluster_perm"],
                        })
            if m_obj:
                exp_e[m_tag] = m_obj

    stats["multiplicity_primary_family"] = _holm_bonferroni(primary_tests)

    out_json = repo_root / "runs/master_stats.json"
    out_json.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    _generate_publication_figures(repo_root, s1_jobs, v2_jobs, v3_jobs, v45_jobs, v6_jobs, stats)
    print(
        f"[MASTER ANALYSIS COMPLETE] {out_json} (total_clean_evals={total_evals}, "
        f"hist_changed={stats['parser_audit']['historical_changed_exact_total']})",
        flush=True,
    )
    return stats


# =============================================================================
# 8. Clean, Uncluttered Publication Figures (300 DPI PNG + Vector PDF)
# =============================================================================
def _generate_publication_figures(
    repo_root: Path,
    s1_jobs: dict[str, list[dict[str, Any]]],
    v2_jobs: dict[str, list[dict[str, Any]]],
    v3_jobs: dict[str, list[dict[str, Any]]],
    v45_jobs: dict[str, list[dict[str, Any]]],
    v6_jobs: dict[str, list[dict[str, Any]]],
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
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig_dirs = [repo_root / "paper/figures", repo_root / "paper/latex/figures"]

    # =========================================================================
    # FIGURE 1: Direct Readout vs. CoT Scratchpads + Oracle Text-Only Control
    # =========================================================================
    if v2_jobs and v3_jobs:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))
        ns = [3, 5, 7, 9]
        inline_set = ("svhn_arith", "visual_program")

        def _curve_by_n(
            job_map: dict[str, list[dict[str, Any]]],
            keys: list[str],
            *,
            oracle_id_mode: bool = False,
        ) -> tuple[list[float], list[float]]:
            means, sds = [], []
            for n in ns:
                vals = []
                for k in keys:
                    if k in job_map:
                        sub = [
                            1.0 if r["exact_match"] else 0.0
                            for r in job_map[k]
                            if r["task_type"] in inline_set
                            and (
                                (f"_n{n}_" in str(r["sample_id"]))
                                if oracle_id_mode
                                else (int(r["n_images"]) == n)
                            )
                        ]
                        if sub:
                            vals.append(sum(sub) / len(sub) * 100.0)
                means.append(statistics.mean(vals) if vals else 0.0)
                sds.append(statistics.stdev(vals) if len(vals) > 1 else 0.0)
            return means, sds

        series: list[tuple[Any, ...]] = [
            (v2_jobs, [f"model_a_s{s}_in" for s in (42, 43, 44)], "Direct QLoRA · I-Idx (3B)", ":", "s", "#60a5fa", False),
            (v2_jobs, [f"model_b_s{s}_in" for s in (42, 43, 44)], "Direct QLoRA · B-Idx (3B)", ":", "^", "#fdba74", False),
            (v3_jobs, [f"model_a_cot_s{s}_in" for s in (42, 43, 44)], "CoT QLoRA · I-Idx (3B)", "-", "o", "#1d4ed8", False),
            (v3_jobs, [f"model_b_cot_s{s}_in" for s in (42, 43, 44)], "CoT QLoRA · B-Idx (3B)", "--", "D", "#ea580c", False),
        ]
        if "oracle_qwen3b_cot_interleaved_idx" in v6_jobs:
            series.append(
                (v6_jobs, ["oracle_qwen3b_cot_interleaved_idx"], "Oracle Text-Only CoT (3B, 0% OCR err)", "-.", "P", "#7c3aed", True)
            )
        if "gemini35flash_cot_interleaved_idx" in v3_jobs and "gemini35flash_cot_batched_idx" in v3_jobs:
            series += [
                (v3_jobs, ["gemini35flash_cot_interleaved_idx"], "Gemini 3.5 Flash CoT · I-Idx", "-", "*", "#059669", False),
                (v3_jobs, ["gemini35flash_cot_batched_idx"], "Gemini 3.5 Flash CoT · B-Idx", "--", "v", "#dc2626", False),
            ]

        for jmap, ks, lbl, ls, mk, col, omode in series:
            if any(k in jmap for k in ks):
                m, sd = _curve_by_n(jmap, ks, oracle_id_mode=omode)
                ax1.errorbar(ns, m, yerr=sd, linestyle=ls, marker=mk, color=col, linewidth=1.9, capsize=3, label=lbl)

        ax1.axvspan(5.4, 9.3, color="#fef3c7", alpha=0.30, label=r"OOD Length ($N_{\mathrm{img}} \in \{7, 9\}$)")
        ax1.set_title(r"(a) Scaling Across $N_{\mathrm{img}}$ on Inline Operator Tasks ($n=160, K=80$)", pad=8)
        ax1.set_xlabel(r"Images per Prompt ($N_{\mathrm{img}}$)")
        ax1.set_ylabel("Exact-Match Accuracy (%)")
        ax1.set_xticks(ns)
        ax1.set_yticks([0, 20, 40, 60, 80, 100])
        ax1.set_ylim(-4, 105)
        ax1.grid(True, alpha=0.25)
        ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7.2, framealpha=0.95)

        tasks_order = [
            ("svhn_arith", "SVHN Arith\n(Inline Ops, K=40)"),
            ("visual_program", "Visual Program\n(Inline Steps, K=40)"),
            ("receipt_audit", "Receipt Audit\n(Doc Headers, K=40)"),
        ]
        x = np.arange(len(tasks_order))
        bars_spec: list[tuple[str, dict[str, list[dict[str, Any]]], list[str], str]] = [
            ("CoT QLoRA · I-Idx (3 seeds)", v3_jobs, [f"model_a_cot_s{s}_in" for s in (42, 43, 44)], "#1d4ed8"),
            ("CoT QLoRA · B-Idx (3 seeds)", v3_jobs, [f"model_b_cot_s{s}_in" for s in (42, 43, 44)], "#ea580c"),
        ]
        if "oracle_qwen3b_cot_interleaved_idx" in v6_jobs:
            bars_spec.append(("Oracle Text-Only CoT (3B)", v6_jobs, ["oracle_qwen3b_cot_interleaved_idx"], "#7c3aed"))
        if "gemini35flash_cot_interleaved_idx" in v3_jobs and "gemini35flash_cot_batched_idx" in v3_jobs:
            bars_spec += [
                ("Gemini 3.5 Flash · I-Idx", v3_jobs, ["gemini35flash_cot_interleaved_idx"], "#059669"),
                ("Gemini 3.5 Flash · B-Idx", v3_jobs, ["gemini35flash_cot_batched_idx"], "#dc2626"),
            ]
        w = 0.78 / max(1, len(bars_spec))
        offsets = np.linspace(-w * (len(bars_spec) - 1) / 2, w * (len(bars_spec) - 1) / 2, len(bars_spec))
        for off, (blbl, jmap, ks, col) in zip(offsets, bars_spec):
            means, sds = [], []
            for tkey, _ in tasks_order:
                per_s = []
                for k in ks:
                    if k in jmap:
                        sub = [1.0 if r["exact_match"] else 0.0 for r in jmap[k] if r["task_type"] == tkey]
                        if sub:
                            per_s.append(sum(sub) / len(sub) * 100.0)
                means.append(statistics.mean(per_s) if per_s else 0.0)
                sds.append(statistics.stdev(per_s) if len(per_s) > 1 else 0.0)
            ax2.bar(x + off, means, width=w * 0.92, yerr=sds, capsize=2.3, color=col, alpha=0.92, label=blbl)

        ax2.set_title("(b) Study 3 CoT Accuracy by Task Structure ($n=240, K=120$)", pad=8)
        ax2.set_xticks(x)
        ax2.set_xticklabels([lbl for _, lbl in tasks_order])
        ax2.set_ylabel("Final Answer Accuracy (%)")
        ax2.set_yticks([0, 20, 40, 60, 80, 100])
        ax2.set_ylim(0, 106)
        ax2.grid(True, axis="y", alpha=0.25)
        ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7.3, framealpha=0.95)

        fig.tight_layout()
        _save_dual(fig, "fig1_cot_breakthrough_and_dissociation", fig_dirs)
        plt.close(fig)

    # =========================================================================
    # FIGURE 2: Mechanistic Interventions (Causal Flow vs PosGap) & Target Grounding
    # =========================================================================
    curves = stats.get("mechanistic_curves", {})
    exp_a = stats.get("study6_revision", {}).get("exp_a_causal_and_posgap", {})
    if "v6_qwen3b_I_vs_Bpre_idx" in curves and "s1_qwen3b_interleaved_idx_summary" in exp_a:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))

        # Panel A: Target-Image Attention Share p_{k*} across depth on matched n=90 items (Critique #3!)
        c_q3 = curves["v6_qwen3b_I_vs_Bpre_idx"]
        xs = [p["depth_norm"] for p in c_q3 if "target_share_interleaved" in p]
        ys_i = [p["target_share_interleaved"] * 100.0 for p in c_q3 if "target_share_interleaved" in p]
        ys_b = [p["target_share_batched"] * 100.0 for p in c_q3 if "target_share_batched" in p]
        # Exact uniform-chance expectation across n=90 single-target items (50 attr_swap N in {2,4,6,8,10} + 40 kv N in {4,6,8,10})
        chance_pct = ((10 * (1/2 + 1/4 + 1/6 + 1/8 + 1/10)) + (10 * (1/4 + 1/6 + 1/8 + 1/10))) / 90.0 * 100.0
        ax1.axhline(chance_pct, color="#64748b", linestyle=":", linewidth=1.2, label=f"Uniform Chance Baseline ({chance_pct:.1f}%)")
        ax1.plot(xs, ys_i, "-", marker="o", markersize=3.1, linewidth=2.0, color="#1d4ed8", label="I-Idx (Inline, $\\Delta_{\\mathrm{pos}}=0$)")
        if "v6_qwen3b_I_vs_Bsuf_idx" in curves:
            c_bs = curves["v6_qwen3b_I_vs_Bsuf_idx"]
            ys_bs = [p["target_share_batched"] * 100.0 for p in c_bs if "target_share_batched" in p]
            if len(ys_bs) == len(xs):
                ax1.plot(xs, ys_bs, "-", linewidth=1.7, color="#0d9488", label="B-Suf-Idx (Text $\\to$ Gallery)")
        ax1.plot(xs, ys_b, "--", marker="s", markersize=2.7, linewidth=1.8, color="#ea580c", label="B-Pre-Idx (Gallery $\\to$ Text)")
        if "v6_qwen3b_I_vs_posgap1024_idx" in curves:
            c_pg = curves["v6_qwen3b_I_vs_posgap1024_idx"]
            ys_pg = [p["target_share_batched"] * 100.0 for p in c_pg if "target_share_batched" in p]
            if len(ys_pg) == len(xs):
                ax1.plot(xs, ys_pg, "-.", marker="^", markersize=2.7, linewidth=1.8, color="#7c3aed", label=r"I-Idx + MRoPE $\Delta_{\mathrm{pos}}=+1024$")

        ax1.set_title("(a) Queried Target-Image Attention Share $p_{k^*}$ Across Depth ($n=90$)")
        ax1.set_xlabel("Normalized Decoder Depth  $l / (L - 1)$")
        ax1.set_ylabel("Target-Image Attention Share (%)")
        ax1.set_ylim(16.0, max(ys_i + ys_b) + 3.5)
        ax1.grid(True, alpha=0.25)
        ax1.legend(loc="upper left", fontsize=7.2, framealpha=0.94)

        # Panel B: Causal Flow (`B-Suf`) vs MRoPE Rotary Gap (`PosGap`) Accuracy Decomposition (Critique #2!)
        arm_specs = [
            ("s1_qwen3b_interleaved_idx_summary", "I-Idx\n($\\Delta_{\\mathrm{pos}}=0$)", "#1d4ed8"),
            ("s1_qwen3b_posgap256_idx_summary", "I-Idx\nPosGap +256", "#3b82f6"),
            ("s1_qwen3b_posgap1024_idx_summary", "I-Idx\nPosGap +1024", "#7c3aed"),
            ("s1_qwen3b_batched_suffix_idx_summary", "B-Suf-Idx\n(Text$\\to$Imgs)", "#0d9488"),
            ("s1_qwen3b_batched_prefix_idx_summary", "B-Pre-Idx\n(Imgs$\\to$Text)", "#ea580c"),
        ]
        present_arms = [(k, lbl, col) for k, lbl, col in arm_specs if k in exp_a]
        xa = np.arange(len(present_arms))
        accs = [exp_a[k]["acc"] for k, _, _ in present_arms]
        cols = [col for _, _, col in present_arms]
        bars = ax2.bar(xa, accs, width=0.56, color=cols, alpha=0.92)
        for bar, val in zip(bars, accs):
            ax2.annotate(
                f"{val:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8.2,
                fontweight="bold",
            )
        ax2.set_title("(b) Disentangling Rotary Distance vs. Causal Flow (Study 1, $K=190$)")
        ax2.set_xticks(xa)
        ax2.set_xticklabels([lbl for _, lbl, _ in present_arms], fontsize=8.1)
        ax2.set_ylabel("Exact-Match Accuracy (%)")
        ax2.set_ylim(0, max(accs) + 12)
        ax2.grid(True, axis="y", alpha=0.25)

        fig.tight_layout()
        _save_dual(fig, "fig2_cross_architecture_rope_and_entropy", fig_dirs)
        plt.close(fig)
    else:
        # Fallback to 4-architecture Study 4 plot when v6 is not yet present
        arch_curve_specs = [
            ("qwen3b_s1", "Qwen2.5-VL-3B (36L · 3D MRoPE)", "#1d4ed8", "-"),
            ("qwen7b_s1", "Qwen2.5-VL-7B (28L · 3D MRoPE)", "#0284c7", "--"),
            ("smolvlm2_s1", "SmolVLM2-2.2B (24L · 1D RoPE)", "#059669", "-"),
            ("llava7b_s1", "LLaVA-Interleave-7B (32L · 1D RoPE)", "#7c3aed", "-."),
        ]
        if any(k in curves for k, *_ in arch_curve_specs):
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6))
            ax1.axhline(0.0, color="#64748b", linewidth=1.0, linestyle=":")
            max_dh_s1 = 0.13
            for key, lbl, col, ls in arch_curve_specs:
                if key in curves:
                    pts = curves[key]
                    ys = [p["delta_h"] for p in pts]
                    if ys:
                        max_dh_s1 = max(max_dh_s1, max(ys))
                    ax1.plot([p["depth_norm"] for p in pts], ys, linestyle=ls, marker="o", markersize=3.0, linewidth=1.8, color=col, label=lbl)
            ax1.set_title("(a) Descriptive Layer-Entropy Profile $\\Delta H$ Across Depth")
            ax1.set_xlabel("Normalized Decoder Depth  $l / (L - 1)$")
            ax1.set_ylabel("$\\Delta H = H(\\mathrm{Batched}) - H(\\mathrm{Interleaved})$")
            ax1.set_ylim(-0.032, max_dh_s1 + 0.048)
            ax1.grid(True, alpha=0.25)
            ax1.legend(loc="upper right", fontsize=7.2, framealpha=0.94)

            arch_labels, delta_idx, delta_none = [], [], []
            for key, short_lbl in [
                ("qwen3b_s1", "Qwen2.5-VL-3B"),
                ("qwen7b_s1", "Qwen2.5-VL-7B"),
                ("smolvlm2_s1", "SmolVLM2-2.2B"),
                ("llava7b_s1", "LLaVA-Inter.-7B"),
            ]:
                entry = stats["study4_cross_arch"].get(key)
                if entry and "idx" in entry:
                    arch_labels.append(short_lbl)
                    delta_idx.append(entry["idx"]["delta_pp"])
                    delta_none.append(entry.get("none", {}).get("delta_pp", 0.0))
            if arch_labels:
                x = np.arange(len(arch_labels))
                w = 0.34
                ax2.axhline(0.0, color="#64748b", linewidth=1.0)
                ax2.bar(x - w / 2, delta_idx, width=w, color="#1d4ed8", label="Explicit Tags ([IMG_k])")
                ax2.bar(x + w / 2, delta_none, width=w, color="#0d9488", label="Untagged (none)")
                ax2.set_title("(b) Study 4 Zero-Shot Inline Gain ($K=190$)")
                ax2.set_xticks(x)
                ax2.set_xticklabels(arch_labels)
                ax2.set_ylabel("Accuracy Gain $\\Delta$Acc (pp)")
                ax2.grid(True, axis="y", alpha=0.25)
                ax2.legend(loc="upper right", fontsize=7.6)
            fig.tight_layout()
            _save_dual(fig, "fig2_cross_architecture_rope_and_entropy", fig_dirs)
            plt.close(fig)

    # =========================================================================
    # FIGURE 3: Real-World MuirBench Topological Dissociation & Expanded n=720
    # =========================================================================
    muir_stats = stats.get("study5_muirbench", {})
    exp_e = stats.get("study6_revision", {}).get("exp_e_muirbench_expanded", {})
    model_order = [
        ("qwen3b_muir", "Qwen2.5-VL\n3B"),
        ("qwen7b_muir", "Qwen2.5-VL\n7B"),
        ("smolvlm2_muir", "SmolVLM2\n2.2B"),
        ("llava7b_muir", "LLaVA-Inter.\n7B"),
        ("gemini35flash_muir", "Gemini 3.5\nFlash"),
    ]
    present = [(k, lbl) for k, lbl in model_order if k in muir_stats and isinstance(muir_stats[k], dict) and "idx" in muir_stats[k]]
    if present:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.7))
        x = np.arange(len(present))
        w = 0.20
        d_none_inl = [muir_stats[k].get("none", {}).get("inline_interleaved", {}).get("delta_pp", 0.0) for k, _ in present]
        p_none_inl = [muir_stats[k].get("none", {}).get("inline_interleaved", {}).get("p_cluster_perm", 1.0) for k, _ in present]
        d_none_gal = [muir_stats[k].get("none", {}).get("contiguous_gallery", {}).get("delta_pp", 0.0) for k, _ in present]
        d_idx_inl = [muir_stats[k]["idx"]["inline_interleaved"]["delta_pp"] for k, _ in present]
        p_idx_inl = [muir_stats[k]["idx"]["inline_interleaved"]["p_cluster_perm"] for k, _ in present]
        d_idx_gal = [muir_stats[k]["idx"]["contiguous_gallery"]["delta_pp"] for k, _ in present]

        ax1.axhline(0.0, color="#64748b", linewidth=1.0)
        b_ni = ax1.bar(x - 1.5 * w, d_none_inl, width=w * 0.94, color="#0d9488", label="Untagged · Inline ($K=62$)")
        ax1.bar(x - 0.5 * w, d_none_gal, width=w * 0.94, color="#99f6e4", edgecolor="#0f766e", linewidth=0.6, label="Untagged · Gallery ($K=58$)")
        b_ii = ax1.bar(x + 0.5 * w, d_idx_inl, width=w * 0.94, color="#2563eb", label="[IMG_k] · Inline ($K=62$)")
        ax1.bar(x + 1.5 * w, d_idx_gal, width=w * 0.94, color="#cbd5e1", edgecolor="#475569", linewidth=0.6, label="[IMG_k] · Gallery ($K=58$)")

        for bars, ps in ((b_ni, p_none_inl), (b_ii, p_idx_inl)):
            for bar, pv in zip(bars, ps):
                h = bar.get_height()
                ax1.annotate(
                    f"{h:+.1f}{_p_stars(pv)}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3 if h >= 0 else -11),
                    textcoords="offset points",
                    ha="center",
                    fontsize=6.8,
                    fontweight="bold",
                )
        ax1.set_title("(a) Study 5 MuirBench Layout Gain by Topology ($n=240, K=120$)")
        ax1.set_xticks(x)
        ax1.set_xticklabels([lbl for _, lbl in present], fontsize=8.3)
        ax1.set_ylabel("Accuracy Gain $\\Delta$Acc (pp)")
        all_d = d_none_inl + d_none_gal + d_idx_inl + d_idx_gal
        ax1.set_ylim(min(min(all_d), 0.0) - 4.5, max(max(all_d), 0.0) + 5.8)
        ax1.grid(True, axis="y", alpha=0.25)
        ax1.legend(loc="upper right", fontsize=7.2, framealpha=0.94)

        if any(m in exp_e for m in ("qwen3b", "qwen7b", "smolvlm2")):
            # Panel B: Expanded High-Power MuirBench (up to n=720) with 95% Cluster CIs & Interaction!
            m720_specs = [("qwen3b", "Qwen2.5-VL-3B"), ("qwen7b", "Qwen2.5-VL-7B"), ("smolvlm2", "SmolVLM2-2.2B")]
            m720_pres = [(m, l) for m, l in m720_specs if m in exp_e and "idx" in exp_e[m]]
            x2 = np.arange(len(m720_pres))
            w2 = 0.20
            for idx_bar, (suf, topo_k, col_b, lbl_b, shift) in enumerate([
                ("none", "inline_interleaved", "#0d9488", "Untagged · Inline", -1.5 * w2),
                ("none", "contiguous_gallery", "#99f6e4", "Untagged · Gallery", -0.5 * w2),
                ("idx", "inline_interleaved", "#2563eb", "[IMG_k] · Inline", +0.5 * w2),
                ("idx", "contiguous_gallery", "#cbd5e1", "[IMG_k] · Gallery", +1.5 * w2),
            ]):
                ys = [exp_e[m][suf][topo_k]["delta_pp"] for m, _ in m720_pres]
                ylo = [ys[i] - exp_e[m720_pres[i][0]][suf][topo_k]["delta_ci95_pp"][0] for i in range(len(ys))]
                yhi = [exp_e[m720_pres[i][0]][suf][topo_k]["delta_ci95_pp"][1] - ys[i] for i in range(len(ys))]
                ax2.bar(x2 + shift, ys, width=w2 * 0.92, yerr=[ylo, yhi], capsize=2.5, color=col_b, edgecolor="#334155", linewidth=0.5, label=lbl_b)
            ax2.axhline(0.0, color="#64748b", linewidth=1.0)
            n720_tot = stats["independent_problem_counts"].get("study6_muirbench_expanded_items") or 720
            ax2.set_title(f"(b) Expanded MuirBench ($n={n720_tot}$, includes the $n=240$ items; post hoc)")
            ax2.set_xticks(x2)
            ax2.set_xticklabels([l for _, l in m720_pres], fontsize=8.6)
            ax2.set_ylabel("Accuracy Gain $\\Delta$Acc (pp)")
            ax2.grid(True, axis="y", alpha=0.25)
            ax2.legend(loc="upper right", fontsize=7.3, framealpha=0.94)
        else:
            ax2.axhline(0.0, color="#64748b", linewidth=1.0, linestyle=":")
            for key, lbl, col, ls in [
                ("qwen3b_muir", "Qwen2.5-VL-3B (36L)", "#1d4ed8", "-"),
                ("qwen7b_muir", "Qwen2.5-VL-7B (28L)", "#0284c7", "--"),
                ("smolvlm2_muir", "SmolVLM2-2.2B (24L)", "#059669", "-"),
                ("llava7b_muir", "LLaVA-Interleave-7B (32L)", "#7c3aed", "-."),
            ]:
                if key in curves:
                    pts = curves[key]
                    ax2.plot([p["depth_norm"] for p in pts], [p["delta_h"] for p in pts], linestyle=ls, marker="o", markersize=3.0, linewidth=1.8, color=col, label=lbl)
            ax2.set_title("(b) MuirBench Descriptive Layer-Entropy $\\Delta H$")
            ax2.set_xlabel("Normalized Decoder Depth  $l / (L - 1)$")
            ax2.set_ylabel("$\\Delta H = H(\\mathrm{Batched}) - H(\\mathrm{Interleaved})$")
            ax2.grid(True, alpha=0.25)
            ax2.legend(loc="upper right", fontsize=7.2)

        fig.tight_layout()
        _save_dual(fig, "fig3_muirbench_realworld_dissociation", fig_dirs)
        plt.close(fig)

    # =========================================================================
    # FIGURE 4: Exact BPE Token Budget & Within-Model Reasoning Synthesis
    # =========================================================================
    if v2_jobs and v3_jobs:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.7))

        pts_plot: list[tuple[str, float, float, str, str]] = []
        s2_all = stats.get("study2_direct", {}).get("qlora_3seed", {}).get("all", {})
        s2_tok = stats.get("study2_direct", {}).get("token_accounting", {}).get("mean_bpe_tokens", 2.0)
        if s2_all.get("n_pooled"):
            pts_plot.append((f"Direct QLoRA 3B · I-Idx ({s2_all['mean_a']:.1f}%)", s2_tok, s2_all["mean_a"], "#2563eb", "s"))
            pts_plot.append((f"Direct QLoRA 3B · B-Idx ({s2_all['mean_b']:.1f}%)", s2_tok, s2_all["mean_b"], "#f97316", "v"))

        if "base3b_cot_interleaved_none" in v3_jobs and "base3b_cot_batched_none" in v3_jobs:
            si = stats["study3_cot"]["base3b_cot_interleaved_none_summary"]
            sb = stats["study3_cot"]["base3b_cot_batched_none_summary"]
            pts_plot.append((f"Zero-Shot CoT 3B · I-None ({si['acc']:.1f}%)", si["mean_bpe_tokens"], si["acc"], "#1d4ed8", "o"))
            pts_plot.append((f"Zero-Shot CoT 3B · B-None ({sb['acc']:.1f}%)", sb["mean_bpe_tokens"], sb["acc"], "#ea580c", "^"))

        s3_q = stats.get("study3_cot", {}).get("qlora_3seed_exact_match", {}).get("all", {})
        s3_tok = stats.get("study3_cot", {}).get("token_accounting", {}).get("mean_bpe_tokens", 50.0)
        if s3_q.get("n_pooled"):
            pts_plot.append((f"CoT QLoRA 3B · I-Idx ({s3_q['mean_a']:.1f}%)", s3_tok, s3_q["mean_a"], "#1e40af", "D"))
            pts_plot.append((f"CoT QLoRA 3B · B-Idx ({s3_q['mean_b']:.1f}%)", s3_tok, s3_q["mean_b"], "#c2410c", "P"))

        if "gemini35flash_cot_interleaved_idx_summary" in stats["study3_cot"]:
            gi_s = stats["study3_cot"]["gemini35flash_cot_interleaved_idx_summary"]
            gb_s = stats["study3_cot"]["gemini35flash_cot_batched_idx_summary"]
            pts_plot.append((f"Gemini 3.5 Flash · I-Idx ({gi_s['acc']:.1f}%)", gi_s["mean_bpe_tokens"], gi_s["acc"], "#059669", "*"))
            pts_plot.append((f"Gemini 3.5 Flash · B-Idx ({gb_s['acc']:.1f}%)", gb_s["mean_bpe_tokens"], gb_s["acc"], "#dc2626", "X"))

        for lbl, tx, ay, col, mk in pts_plot:
            ax1.scatter([max(1.0, tx)], [ay], color=col, marker=mk, s=88, zorder=4, label=lbl)

        ax1.set_xscale("log")
        ax1.set_title("(a) Accuracy vs. Exact Tokenizer Output Length (Studies 2–3, $n=240$)")
        ax1.set_xlabel("Observed Mean Generated BPE / Candidate Tokens (log scale)")
        ax1.set_ylabel("Exact-Match Accuracy (%)")
        ax1.set_yticks([0, 20, 40, 60, 80, 100])
        ax1.set_ylim(-3, 106)
        ax1.grid(True, which="both", alpha=0.25)
        ax1.legend(loc="upper left", fontsize=6.9, framealpha=0.94)

        exp_d = stats.get("study6_revision", {}).get("exp_d_within_model_reasoning_budget", {})
        if "qwen3b_direct_none" in exp_d and "qwen3b_cot_none" in exp_d:
            # Panel B: Within-Model Reasoning-Budget Comparison on MuirBench (Critique #5!)
            cats = []
            i_accs, b_accs = [], []
            for key_d, lbl_d in [
                ("qwen3b_direct_none", "3B Direct\nUntagged"),
                ("qwen3b_cot_none", "3B CoT\nUntagged"),
                ("qwen3b_direct_idx", "3B Direct\n[IMG_k]"),
                ("qwen3b_cot_idx", "3B CoT\n[IMG_k]"),
                ("qwen7b_direct_none", "7B Direct\nUntagged"),
                ("qwen7b_cot_none", "7B CoT\nUntagged"),
                ("qwen7b_direct_idx", "7B Direct\n[IMG_k]"),
                ("qwen7b_cot_idx", "7B CoT\n[IMG_k]"),
            ]:
                if key_d in exp_d:
                    cats.append(lbl_d)
                    i_accs.append(exp_d[key_d]["inline_interleaved"]["acc_a"])
                    b_accs.append(exp_d[key_d]["inline_interleaved"]["acc_b"])
            xd = np.arange(len(cats))
            wd = 0.36
            ax2.bar(xd - wd / 2, i_accs, width=wd, color="#1d4ed8", label="Interleaved (Inline Tasks)")
            ax2.bar(xd + wd / 2, b_accs, width=wd, color="#ea580c", label="Batched Prefix (Inline Tasks)")
            ax2.set_title("(b) Within-Model Direct vs. CoT Reasoning on MuirBench ($K=62$)")
            ax2.set_xticks(xd)
            ax2.set_xticklabels(cats, fontsize=7.5)
            ax2.set_ylabel("Inline-Task Accuracy (%)")
            ax2.set_ylim(0, max(i_accs + b_accs) + 12)
            ax2.grid(True, axis="y", alpha=0.25)
            ax2.legend(loc="upper left", fontsize=7.4, framealpha=0.94)
        else:
            ax2.axhline(0.0, color="#64748b", linewidth=1.0, linestyle=":")
            for key, lbl, col, ls in [
                ("qwen3b_s1", "Study 1 · Synthetic Diagnostic", "#1d4ed8", "-"),
                ("qwen3b_v2_qlora", "Study 2 · Direct QLoRA", "#0284c7", "--"),
                ("qwen3b_cot_qlora", "Study 3 · Scratchpad CoT QLoRA", "#7c3aed", "-."),
                ("qwen3b_muir", "Study 5 · MuirBench Photos", "#059669", "-"),
            ]:
                if key in curves:
                    pts = curves[key]
                    ax2.plot([p["layer"] for p in pts], [p["delta_h"] for p in pts], linestyle=ls, marker="o", markersize=2.8, linewidth=1.8, color=col, label=lbl)
            ax2.set_title("(b) Qwen2.5-VL-3B 36-Layer $\\Delta H(l)$ Across Domains")
            ax2.set_xlabel("Decoder Layer  $l \\in [0, 35]$")
            ax2.set_ylabel("$\\Delta H = H(\\mathrm{Batched}) - H(\\mathrm{Interleaved})$")
            ax2.grid(True, alpha=0.25)
            ax2.legend(loc="upper right", fontsize=7.2)

        fig.tight_layout()
        _save_dual(fig, "fig4_three_regime_synthesis", fig_dirs)
        plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    run_master_analysis(repo_root)


if __name__ == "__main__":
    main()
