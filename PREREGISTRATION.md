# Pre-registration: Study 6 (confirmatory replication)

**Status: planned, not yet run.** This file is committed *before* any Study 6 data is collected. Its git
commit hash is the timestamp. Any change after data collection starts will be listed at the bottom
with a reason.

## Why this study exists

The tagged inline-vs-hoisted result on real photos is the claim most likely to be overstated:

- At n = 240 MuirBench items, `Qwen2.5-VL-3B` showed +4.0 points (p = 0.40, not significant).
- We then expanded to n = 720. That decision was made *after* seeing the null, and the 720 items include
  the original 240. The pooled result was +7.0 points (p = 0.0077).
- The 480 added items alone gave +8.1 points (p = 0.013), which is encouraging. But a data-dependent
  expansion is not a replication, and `Qwen2.5-VL-7B` showed nothing (−0.3 points).

Study 6 tests that one claim on items no model in this project has seen, with every analysis choice fixed
in advance.

## The one question

With explicit `[IMG_k]` labels in both layouts, does keeping images inline (`I-Idx`) beat hoisting them
to the top of the prompt (`B-Pre-Idx`) on natural-image multi-image questions whose wording places
images inline?

## Hypotheses

| ID | Model | Prediction | Test |
|---|---|---|---|
| H1 | `Qwen/Qwen2.5-VL-3B-Instruct` | Inline > hoisted | Two-sided pair-clustered sign-flip permutation test |
| H2 | `Qwen/Qwen2.5-VL-7B-Instruct` | No meaningful difference | TOST equivalence at ±5 points |

H1 and H2 are the only confirmatory tests. Holm–Bonferroni is applied across the two.

## Items

1. Start from all MuirBench items (`MUIRBENCH/MuirBench`, test split).
2. Exclude every `muir_idx` that appears in `runs/v6_revision_results/evals/muir720_qwen3b_interleaved_idx.jsonl`
   (this covers the n = 240 and n = 720 samples).
3. Keep items whose prompt topology is `inline_interleaved` (same classifier as
   `training/dataset_v5_muirbench.py`, unchanged).
4. Keep both members of every counterpart pair, or neither.
5. Use **all** remaining items. No sub-sampling, so there's nothing to choose.

The resulting item list and its SHA-256 are committed to `runs/v7_prereg/items.jsonl` before any model
is loaded.

**Sample size.** From the n = 720 run, the 3B discordance rate on inline items is 22.6%. Because first
estimates tend to be inflated, we plan for a 5-point effect rather than the observed 7. An exact McNemar
test at 80% power and α = 0.025 (Holm's worst case) needs about **860 items**. We expect roughly 900 fresh
inline items, based on MuirBench's 2,600 total and the ~50% inline rate in our earlier samples. If fewer
than 860 exist, we run all of them anyway and report the achieved power.

## Fixed settings

Identical to the n = 720 run, and not to be tuned:

- 4-bit NF4, `fp16` compute, single Tesla T4.
- `min_pixels = max_pixels = 200,704` (256 visual tokens per image).
- Greedy decoding, `max_new_tokens = 32`, direct multiple-choice answer.
- Prompt compiler `core/compiler.py` and parser `classify_prediction(answer_mode="mcq")` in
  `core/providers/hf_probe.py`, frozen at the commit that adds this file.

## Analysis (fixed in advance)

- **Primary metric:** exact-match accuracy, `I-Idx` minus `B-Pre-Idx`, per model.
- **Clustering:** counterpart pairs (`min(muir_idx, counterpart_idx)`), the same scheme as the paper.
- **H1:** `_cluster_paired_inference` in `training/master_analysis.py`: Rademacher sign-flip,
  10,000 permutations, seed 42, two-sided. Supported if Δ > 0 and Holm-adjusted p < 0.05.
- **H2:** cluster TOST at ±5 points from the same function. Supported if Holm-adjusted p_TOST < 0.05.
- **Report regardless of outcome:** Δ, 95% cluster-bootstrap CI, raw and Holm p for both models.

## Rules

- No peeking: the analysis script runs once, after both models finish.
- No stopping early and no adding items.
- Exclusions only for items that fail to load or crash the model. Every exclusion is listed with its
  reason, and the count is reported.
- Anything not listed above is **exploratory** and labelled that way, for example: untagged arms,
  gallery-topology items, per-task breakdowns, and a "question echoing" arm that repeats the question on
  both sides of the images (Abhinandan et al., 2026, arXiv:2607.15565).

## What would change our conclusions

- **H1 supported:** the paper keeps the tagged 3B real-photo effect as a finding, citing Study 6 as the
  confirmation.
- **H1 not supported:** the paper reports the tagged real-photo effect as not replicated, and the
  practical advice narrows to "label your images; inline placement matters mainly when images are
  unlabelled."

## Changes after data collection started

_None yet._
