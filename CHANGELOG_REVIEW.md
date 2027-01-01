# Changes made after the January 2027 external review

An outside reader went through the repository and raised six points. This file records what each point
was, what checking the raw data showed, and what changed. Every number here can be reproduced with
`uv run python scripts/audit_reviewer_checks.py`.

| # | Reviewer's point | What the data showed | What changed |
|---|---|---|---|
| 1 | Study 1 logs have 380 rows per condition but the paper reports 190; the logs give 35.0% vs 27.1%, the paper ~48% vs ~37%. | Correct observation with an innocent cause. Each log holds the 190 original problems plus 190 shuffled copies (`permutation_seed = 101`) whose answer keys were never recomputed (190/190 keep the original key). The reviewer's figures are the pooled 380-row numbers from an old auto-generated report. On the 190 valid rows, the headline holds and gets slightly stronger under strict re-scoring: 47.9% vs 37.4%, 23 vs 3, p = 8.8e-5. No duplicate rows. | Added [`runs/t4_massive_results/README.md`](runs/t4_massive_results/README.md); moved the old report and figures to `legacy_380rows/` with a do-not-cite banner; `training/analyze.py` now drops shuffled rows by default; added [`docs/walkthrough_study1.md`](docs/walkthrough_study1.md). |
| 2 | The README overclaims ("more than doubles", "3.8× lower variance"); the paper calls the pooled gain non-significant. | Correct. The README still described an early Study 2 subtask result that the paper had already downgraded (pooled +2.3 pp, p_Holm = 0.36). | README rewritten so every claim matches the paper, with the null and provisional results stated plainly. |
| 3 | The tagged MuirBench gain is fragile: null at 240, +7 at 720, gone at 7B. | Correct, and worse than stated: the 720 set is a superset of the 240 and was drawn *after* the null. Splitting by origin, the 480 added items alone show +8.1 pp (p = 0.013) on 3B, which is encouraging, but the expansion was data-dependent. 7B: −0.3 pp overall, −3.0 pp on the added items. | Paper abstract, §3.3, §6.1, Figure 3, Table A2, and limitations now call this result post hoc and provisional. Added [`PREREGISTRATION.md`](PREREGISTRATION.md) for a fixed-plan replication on unused items. |
| 4 | The mechanism is overstated: artificial position gaps hurting accuracy doesn't show distance is why hoisting hurts. | Correct. `PosGap` creates position patterns never seen in training; it shows sensitivity, not the cause of the natural penalty. The +256 gap landing near the hoisted accuracy was a coincidence of magnitude. | "isolate causal contributors" / "confirming contributions" language replaced throughout with "sensitive to"; added an interpretation-and-limits paragraph in §4.1 and limitation 5. |
| 5 | Novelty needs positioning against two 2026 arXiv papers. | Both papers are real (checked against the arXiv API). Abhinandan et al. (2607.15565) is closely related, and its single-image "question-first paradox" points the opposite way from our multi-image `batched_suffix` result. | New related-work subsection (§2.5) discussing both; a question-echoing arm added as exploratory in the pre-registration. |
| 6 | Tests and answer parser not checked; possible duplicate rows. | 25/25 tests pass. Study 1 re-scoring with today's strict parser changes 4 of 2,090 clean rows. Zero duplicate rows in any Study 1 log. | New regression test `test_reviewer_audit_reproduces_study1_and_muirbench_accounting` locks these facts in. |

## What was not changed

- No new experiments were run for this revision, and no reported number was altered. Changes are to
  framing, documentation, and the audit trail.
- `runs/master_stats.json` is unchanged. Figure 3 was regenerated only to retitle panel (b) from
  "High-Power" to "post hoc".
