"""Reproduce the quantitative checks raised in the January 2027 external review.

Run from the repo root:

    uv run python scripts/audit_reviewer_checks.py

It reads only committed raw logs under `runs/` and writes:
    runs/audit/reviewer_checks.json   (machine-readable)
    runs/audit/REVIEWER_CHECKS.md     (human-readable summary)

Checks
  1. Study 1 row accounting: why every log has 380 rows while the paper reports 190.
  2. Study 1 answer keys: evidence that the `permutation_seed=101` half was scored
     against answer keys that were never recomputed after the image order was shuffled.
  3. Study 1 strict re-scoring with today's parser (`classify_prediction`).
  4. Where the pooled 380-row numbers (35.0% vs 27.1%) come from.
  5. MuirBench: is the n=720 set independent of the n=240 set? Tagged inline-task
     gains split by item origin, using the paper's pair-clustered sign-flip test.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.providers.hf_probe import classify_prediction  # noqa: E402
from training.analyze import exact_mcnemar_pvalue  # noqa: E402
from training.master_analysis import _cluster_paired_inference  # noqa: E402

S1_DIR = ROOT / "runs" / "t4_massive_results" / "evals"
M240_DIR = ROOT / "runs" / "v4_v5_results" / "evals"
M720_DIR = ROOT / "runs" / "v6_revision_results" / "evals"
OUT_DIR = ROOT / "runs" / "audit"

S1_PAIRS = [
    ("base_interleaved_idx", "base_batched_idx"),
    ("base_interleaved_none", "base_batched_none"),
    ("model_a_on_interleaved_idx", "model_b_on_batched_idx"),
    ("model_a_transfer_batched_idx", "model_b_transfer_interleaved_idx"),
]


def _load(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _pct(k: int, n: int) -> float:
    return round(100.0 * k / n, 1) if n else 0.0


def _mcnemar(a: dict[str, bool], b: dict[str, bool]) -> dict:
    keys = sorted(set(a) & set(b))
    a_only = sum(1 for k in keys if a[k] and not b[k])
    b_only = sum(1 for k in keys if b[k] and not a[k])
    return {
        "n": len(keys),
        "acc_a": _pct(sum(a[k] for k in keys), len(keys)),
        "acc_b": _pct(sum(b[k] for k in keys), len(keys)),
        "a_only": a_only,
        "b_only": b_only,
        "p_exact_mcnemar": float(f"{exact_mcnemar_pvalue(a_only, b_only):.4g}"),
    }


# --------------------------------------------------------------------------- Study 1
def study1_checks() -> dict:
    jobs = {p.stem: _load(p) for p in sorted(S1_DIR.glob("*.jsonl"))}
    accounting, keys_identical, per_task = {}, {}, {}
    clean_stored: dict[str, dict[str, bool]] = {}
    clean_strict: dict[str, dict[str, bool]] = {}
    pooled: dict[str, dict[str, bool]] = {}
    rescore_changes = 0

    for name, rows in jobs.items():
        seeds = Counter(str(r.get("permutation_seed")) for r in rows)
        dup = sum(c - 1 for c in Counter((r["sample_id"], r.get("permutation_seed")) for r in rows).values() if c > 1)
        by_seed = defaultdict(list)
        for r in rows:
            by_seed[str(r.get("permutation_seed"))].append(bool(r["exact_match"]))
        accounting[name] = {
            "rows": len(rows),
            "rows_by_permutation_seed": dict(seeds),
            "duplicate_rows": dup,
            "acc_by_permutation_seed": {k: _pct(sum(v), len(v)) for k, v in by_seed.items()},
            "acc_pooled_all_rows": _pct(sum(bool(r["exact_match"]) for r in rows), len(rows)),
        }

        # Answer keys: same expected_answer for the shuffled copy of each item?
        pair = defaultdict(dict)
        for r in rows:
            pair[r["sample_id"]][str(r.get("permutation_seed"))] = r
        both = [v for v in pair.values() if "None" in v and "101" in v]
        same = sum(1 for v in both if v["None"]["expected_answer"] == v["101"]["expected_answer"])
        keys_identical[name] = {"items_with_both_copies": len(both), "identical_expected_answer": same}

        t = defaultdict(lambda: defaultdict(list))
        for r in rows:
            t[r["task_type"]][str(r.get("permutation_seed"))].append(bool(r["exact_match"]))
        per_task[name] = {
            task: {seed: f"{sum(v)}/{len(v)}" for seed, v in sorted(s.items())} for task, s in sorted(t.items())
        }

        clean = [r for r in rows if r.get("permutation_seed") is None]
        clean_stored[name] = {r["sample_id"]: bool(r["exact_match"]) for r in clean}
        strict = {}
        for r in clean:
            ok, _ = classify_prediction(r["prediction"], r["expected_answer"], [], answer_mode="direct")
            strict[r["sample_id"]] = ok
            rescore_changes += int(ok != bool(r["exact_match"]))
        clean_strict[name] = strict
        pooled[name] = {f"{r['sample_id']}|{r.get('permutation_seed')}": bool(r["exact_match"]) for r in rows}

    return {
        "accounting": accounting,
        "answer_keys_identical_across_shuffle": keys_identical,
        "per_task_correct_by_seed": per_task,
        "strict_rescore_changed_rows_clean_split": rescore_changes,
        "strict_rescore_total_rows_clean_split": sum(len(v) for v in clean_strict.values()),
        "paired_tests_clean_stored": {f"{a} vs {b}": _mcnemar(clean_stored[a], clean_stored[b]) for a, b in S1_PAIRS},
        "paired_tests_clean_strict": {f"{a} vs {b}": _mcnemar(clean_strict[a], clean_strict[b]) for a, b in S1_PAIRS},
        "paired_tests_pooled_380_INVALID": {f"{a} vs {b}": _mcnemar(pooled[a], pooled[b]) for a, b in S1_PAIRS},
    }


# --------------------------------------------------------------------------- MuirBench
def _pair_id(r: dict) -> str:
    mid, cid = str(r.get("muir_idx", "")), str(r.get("counterpart_idx", "")).strip()
    if mid.isdigit() and cid.isdigit():
        lo, hi = sorted((int(mid), int(cid)))
        return f"muir_pair_{lo:04d}_{hi:04d}"
    return str(r["sample_id"])


def muirbench_checks() -> dict:
    ids_240 = {r["sample_id"] for r in _load(M240_DIR / "qwen3b_muir_interleaved_idx.jsonl")}
    ids_720 = {r["sample_id"] for r in _load(M720_DIR / "muir720_qwen3b_interleaved_idx.jsonl")}
    out: dict = {
        "n240": len(ids_240),
        "n720": len(ids_720),
        "overlap": len(ids_240 & ids_720),
        "n240_is_subset_of_n720": ids_240 <= ids_720,
        "tagged_inline_topology": {},
        "untagged_inline_topology": {},
    }
    for idx_tag, bucket in (("idx", "tagged_inline_topology"), ("none", "untagged_inline_topology")):
        for model in ("qwen3b", "qwen7b", "smolvlm2"):
            inter = {r["sample_id"]: r for r in _load(M720_DIR / f"muir720_{model}_interleaved_{idx_tag}.jsonl")}
            batch = {r["sample_id"]: r for r in _load(M720_DIR / f"muir720_{model}_batched_{idx_tag}.jsonl")}
            res = {}
            for subset, keep in (
                ("all_720", lambda s: True),
                ("original_240_items", lambda s: s in ids_240),
                ("added_480_items", lambda s: s not in ids_240),
            ):
                keys = [k for k in inter if keep(k) and inter[k].get("prompt_topology") == "inline_interleaved"]
                clusters: dict[str, list[float]] = defaultdict(list)
                for k in keys:
                    clusters[_pair_id(inter[k])].append(float(bool(inter[k]["exact_match"])) - float(bool(batch[k]["exact_match"])))
                inf = _cluster_paired_inference(clusters)
                acc_i = _pct(sum(bool(inter[k]["exact_match"]) for k in keys), len(keys))
                acc_b = _pct(sum(bool(batch[k]["exact_match"]) for k in keys), len(keys))
                res[subset] = {
                    "n_items": len(keys),
                    "n_pair_clusters": inf["n_clusters"],
                    "acc_interleaved": acc_i,
                    "acc_batched": acc_b,
                    "delta_pp": round(acc_i - acc_b, 1),
                    "ci95_pp": inf["delta_ci95_pp"],
                    "p_clust": inf["p_cluster_perm"],
                }
            out[bucket][model] = res
    return out


# --------------------------------------------------------------------------- report
def render_md(s1: dict, mb: dict) -> str:
    L = [
        "# Reviewer Checks (auto-generated by `scripts/audit_reviewer_checks.py`)",
        "",
        "Every number below is recomputed from the committed raw logs. Re-run the script to verify.",
        "",
        "## 1. Study 1: why the logs have 380 rows and the paper reports 190",
        "",
        "Each Study 1 log contains two copies of the same 190 problems: the original image order",
        "(`permutation_seed = null`) and a shuffled copy (`permutation_seed = 101`).",
        "",
        "| Run | Rows | Original order (null) | Shuffled (101) | Duplicates | Pooled 380 rows |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, a in s1["accounting"].items():
        acc = a["acc_by_permutation_seed"]
        L.append(
            f"| `{name}` | {a['rows']} | {acc.get('None', '-')}% | {acc.get('101', '-')}% | "
            f"{a['duplicate_rows']} | {a['acc_pooled_all_rows']}% |"
        )
    k = s1["answer_keys_identical_across_shuffle"]["base_interleaved_idx"]
    pt = s1["per_task_correct_by_seed"]["base_interleaved_idx"]
    L += [
        "",
        "## 2. Why the shuffled half is invalid",
        "",
        f"For `base_interleaved_idx`, **{k['identical_expected_answer']} of {k['items_with_both_copies']}** shuffled items carry",
        "exactly the same `expected_answer` as the original item, even though the images were re-ordered.",
        "The shuffle moved the images but the answer key was never recomputed, so questions that depend on",
        "image order were graded against the wrong answer. The per-task pattern confirms it: accuracy collapses",
        "only on tasks whose answer depends on which image sits in which slot.",
        "",
        "| Task (`base_interleaved_idx`) | Original order | Shuffled | Order-dependent answer? |",
        "|---|---:|---:|---|",
    ]
    dep = {"attr_swap": "yes", "key_value_lookup": "yes", "arith_chain": "partly", "visual_diff": "no"}
    for task, s in pt.items():
        L.append(f"| `{task}` | {s.get('None', '-')} | {s.get('101', '-')} | {dep.get(task, '?')} |")
    L += [
        "",
        "The bug was fixed for Study 2 onward (`training/dataset_v2.py` builds shuffled twins and recomputes",
        "their answers). For Study 1, only the 190 original-order rows are analysed.",
        "",
        "## 3. Headline Study 1 comparisons",
        "",
        "| Comparison | Pooled 380 rows (invalid) | Clean 190, stored scores | Clean 190, strict re-score |",
        "|---|---|---|---|",
    ]
    for key in s1["paired_tests_clean_stored"]:
        p = s1["paired_tests_pooled_380_INVALID"][key]
        c = s1["paired_tests_clean_stored"][key]
        s = s1["paired_tests_clean_strict"][key]
        L.append(
            f"| `{key}` | {p['acc_a']}% vs {p['acc_b']}% | {c['acc_a']}% vs {c['acc_b']}% "
            f"({c['a_only']}:{c['b_only']}, p={c['p_exact_mcnemar']}) | {s['acc_a']}% vs {s['acc_b']}% "
            f"({s['a_only']}:{s['b_only']}, p={s['p_exact_mcnemar']}) |"
        )
    L += [
        "",
        f"Strict re-scoring with today's parser changes **{s1['strict_rescore_changed_rows_clean_split']} of "
        f"{s1['strict_rescore_total_rows_clean_split']}** clean rows. The reviewer's 35.0% vs 27.1% is the pooled",
        "380-row figure from the old `legacy_report_380rows_DO_NOT_USE.md`; the paper's figures are the clean 190-row split.",
        "",
        "## 4. MuirBench: is n=720 an independent replication of n=240?",
        "",
        f"No. The n=720 sample contains all {mb['overlap']} of the n=240 items (`subset = {mb['n240_is_subset_of_n720']}`).",
        "The expansion was run after the tagged comparison came out null at n=240. Splitting the n=720 result by",
        "item origin (inline-topology items only, pair-clustered sign-flip test, same routine as the paper):",
        "",
        "| Model, tagged `[IMG_k]` | All 720 | Original 240 items | Added 480 items |",
        "|---|---|---|---|",
    ]
    for model, r in mb["tagged_inline_topology"].items():
        cells = []
        for sub in ("all_720", "original_240_items", "added_480_items"):
            x = r[sub]
            cells.append(f"{x['delta_pp']:+.1f} pp (p={x['p_clust']}, K={x['n_pair_clusters']})")
        L.append(f"| `{model}` | " + " | ".join(cells) + " |")
    L += [
        "",
        "Reading: on Qwen2.5-VL-3B the added, previously unseen items show the effect on their own, which is",
        "encouraging. But the decision to expand was data-dependent and the effect is absent at 7B, so the paper",
        "treats the tagged MuirBench result as provisional until a pre-registered replication on fresh items",
        "(see `PREREGISTRATION.md`).",
        "",
    ]
    return "\n".join(L)


def main() -> None:
    s1 = study1_checks()
    mb = muirbench_checks()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "reviewer_checks.json").write_text(json.dumps({"study1": s1, "muirbench": mb}, indent=2), encoding="utf-8")
    md = render_md(s1, mb)
    (OUT_DIR / "REVIEWER_CHECKS.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
