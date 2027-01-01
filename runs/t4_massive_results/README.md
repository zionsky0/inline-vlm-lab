# Study 1 raw results (`t4_massive_results`)

Zero-shot and QLoRA runs on `Qwen2.5-VL-3B-Instruct`, 11 evaluation runs, Colab T4, December 2026.

## Read this before opening the logs

Every file in `evals/` has **380 rows, but only 190 are valid.**

| Rows | `permutation_seed` | What it is | Use it? |
|---:|---|---|---|
| 190 | `null` | The 190 problems in their original image order | **Yes.** All paper numbers use these. |
| 190 | `101` | The same 190 problems with the images shuffled | **No.** See below. |

**Why the shuffled half is invalid.** The shuffle was applied after the problems were generated
(`compile_conversation(..., permutation_seed=101)`). It re-ordered the images but did not recompute
`expected_answer`. For questions whose answer depends on which image is in which slot, the stored key
is now wrong. You can see it in the data: on `attr_swap`, the same model scores 49/50 in the original
order and 16/50 shuffled, while on `visual_diff` (whose answer does not depend on image order) it scores
2/50 both times. Every shuffled item carries exactly the same `expected_answer` as its original.

The bug was caught during Study 1 analysis. Study 2 onward builds shuffled "twins" at generation time
and recomputes their answers (`training/dataset_v2.py`), and `training/analyze.py` now drops
`permutation_seed != null` rows by default.

## Which files to trust

| File | Status |
|---|---|
| `evals/*.jsonl` | Raw logs. Filter to `permutation_seed == null`. |
| `clean_study1_report.md`, `mechanistic_summary.json`, `clean_fig*.png` | Valid, 190-row clean split. |
| `legacy_380rows/` | **Invalid.** Old pooled 380-row report and figures, kept only for transparency. |

## Reproduce the headline number yourself

```bash
uv run python scripts/audit_reviewer_checks.py
```

That script recomputes, from these raw logs: the 380-vs-190 split, the stale-answer-key evidence, the
strict re-score (4 of 2,090 clean rows change), and the headline comparison
(`base_interleaved_idx` 47.9% vs `base_batched_idx` 37.4% under strict scoring, 23 vs 3 discordant
items, exact McNemar p = 8.8e-5). Output: [`../audit/REVIEWER_CHECKS.md`](../audit/REVIEWER_CHECKS.md).

For a by-hand version with no helper code, see [`../../docs/walkthrough_study1.md`](../../docs/walkthrough_study1.md).
