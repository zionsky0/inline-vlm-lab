# Response to Reviewer (ACL/EMNLP-Style Review)

> [!NOTE]
> **Corrected January 2027.** Two statements in this December 2026 letter were too strong and are fixed below:
> (1) the `MuirBench-720` expansion was decided after the tagged `n=240` result came out null and contains those 240 items,
> so its tagged `+7.0 pp` result is post hoc and provisional, not "multiplicity-robust"; and (2) the `PosGap` and
> `batched_suffix` interventions show the model is sensitive to distance and instruction order, not how much of the natural
> hoisting penalty each explains. See [`../CHANGELOG_REVIEW.md`](../CHANGELOG_REVIEW.md) and [`../PREREGISTRATION.md`](../PREREGISTRATION.md).

Thank you for the thorough, constructive, and code-level review. Every critique identified a real opportunity to strengthen soundness, causal identification, statistical inference, or scientific framing. Rather than addressing these solely through prose edits, we executed a **49-job controlled revision experiment suite** (`16,630` new evaluations, bringing the repository total to **`37,320` clean evaluations across `140` runs and `15` QLoRA adapters**), hardened and audited the evaluation parsers, upgraded the statistical analysis pipeline, and substantively reframed the manuscript under your suggested title:

> ***When Does Image Interleaving Help? A Controlled Study of Layout, Indexing, and Reasoning in Vision–Language Models***

All new code, raw JSONL logs (`runs/v6_revision_results/`), statistical outputs (`runs/master_stats.json`), updated figures, and compiled PDFs (`main.pdf`, `main_anonymous.pdf`) are committed on `main` (`bd4142f`) with `24/24` passing unit tests. Below is a point-by-point response to each major weakness and additional comment.

---

## Major Weakness 1 — The "Three-Regime Boundary Law" Is Not Established

**Action taken (reframing + decisive new natural-image experiment):**
- **Reframed as an empirical organizing framework:** We replaced *"Three-Regime Boundary Law"* and emphatic wording (`"universal"`, `"domain-invariant"`, `"eliminates"`, `"absorbs"`) throughout the title, Abstract, Introduction, and Section 7. Zero-error observations are now reported strictly as *zero observed swaps on the evaluated set*.
- **`MuirBench` expansion ($n=720, K=360$ pairs; post hoc):** After the tagged inline estimate from Study 5 came out null ($K=62, p_{\text{clust}} = 0.40$), we enlarged balanced 12-task `MuirBench` to `60/task` (`358` `inline_interleaved` [$K=179$] + `362` `contiguous_gallery` [$K=181$]), keeping the original 240 items:
  - **`Qwen2.5-VL-3B` shows a `+7.0 pp` inline-task advantage even WITH explicit `[IMG_k]` tags** (`50.8%` vs. `43.9%`, 95% cluster CI `[+2.2, +11.7]` pp, $p_{\text{clust}} = 0.0077$, $p_{\text{Holm}} = 0.0385$; the 480 added items alone give `+8.1 pp`, $p_{\text{clust}} = 0.013$). Because the enlargement followed a null result, this is provisional pending the pre-registered replication. Untagged: `+15.9 pp` ($p_{\text{clust}} = 0.0001, p_{\text{Holm}} = 0.001$; direct interaction $+12.9$ pp, $p_{\text{inter}} = 0.0005$).
  - **`Qwen2.5-VL-7B` closes the `[IMG_k]`-tagged natural-image gap** (`53.9%` vs. `54.2%`, `-0.3 pp`), while all `[IMG_k]`-tagged gallery controls across `3B`, `7B`, and `2.2B` are **TOST-equivalent within `±5.0 pp`** ($p_{\text{TOST}} \in [0.0015, 0.033]$).
- **Clarified the CoT distinction:** We explicitly separate *zero-shot* CoT from *supervised* CoT QLoRA and run a within-model Direct vs. CoT comparison on identical T4 hardware (see Response 5).

---

## Major Weakness 2 — Design Does Not Isolate "Physical Rotary Adjacency" or RoPE Mechanism

**Action taken (two orthogonal within-model causal interventions + descriptive cross-architecture framing):**
- **Pure MRoPE Boundary Position-ID Intervention (`PosGap`, $K=190$):** Wrapping `Qwen2_5_VLModel.get_rope_index` (`install_qwen_mrope_posgap`), we hold `input_ids`, causal attention mask, single `[IMG_k]` labels, sequence length $S$, and internal 2D `(T,H,W)` patch offsets **100% invariant** to `I-Idx`, injecting only synthetic rotary spacing $+\Delta_{\text{pos}} \in \{256, 1024\}$ at every text↔image boundary (and updating `rope_deltas`). Accuracy degrades monotonically:
  - `Δ_pos = 0`: **`48.4%`** (`5` swaps)
  - `Δ_pos = +256`: **`36.3%`** (`-12.1 pp`, $24:1$, $p = 1.55 \times 10^{-6}$, `18` swaps)
  - `Δ_pos = +1024`: **`26.3%`** (`-22.1 pp`, $45:3$, $p = 1.31 \times 10^{-10}$, **$p_{\text{Holm}} < 10^{-6}$**, `32` swaps)
  - `key_value_lookup` drops `87.5% -> 45.0% -> 30.0%`.
- **Leftward Causal Instruction Flow Control (`batched_suffix`, `Text -> Gallery`, $K=190$):** Keeping images grouped in a contiguous gallery *after* all instructions and the question recovers **`+6.8 pp`** over `batched_prefix` (`44.2%` vs. `37.4%`, $19:6$, $p = 0.0146$; untagged `B-Suf-None` vs. `B-Pre-None`: `35.8%` vs. `26.3%`, **`+9.5 pp`**, $p = 1.21 \times 10^{-4}$), yet still trails inline co-location (`I-Idx +4.2 pp`, $p = 0.077$; untagged `I-None +11.6 pp`, $p = 5.95 \times 10^{-5}$). Thus **both rotary proximity and leftward causal instruction availability contribute**.
- **Descriptive cross-architecture profiles:** Cross-model depth curves (`SmolVLM2-2.2B` 81 tok/img, `Qwen2.5-VL-3B/7B` 256 tok/img, `LLaVA-Interleave-7B` 729 tok/img) are now explicitly treated as *descriptive* signatures of these specific models rather than isolated 1D-vs.-3D RoPE effects. We also added matched $N \in \{2,4\}$ reporting for `LLaVA-Interleave-7B` (`K=70`).

---

## Major Weakness 3 — Lower Attention Entropy Is Not Evidence of Better Grounding

**Action taken (target-image grounding share, total visual mass, and resolution of `LLaVA`'s anomaly):**
- **Total unnormalized visual attention mass $M_{\text{vis}}$:** Across all four open-weight VLMs, inline placement *increases* unnormalized total visual attention mass by **`51%–86%`** (`Qwen-3B`: `0.137` vs. `0.087`; `Qwen-7B`: `0.120` vs. `0.065`; `SmolVLM2`: `0.070` vs. `0.042`; `LLaVA-7B`: `0.104` vs. `0.077`), ruling out low-mass renormalization artifacts.
- **Queried target-image attention share $p_{k^*}$:** On single-target Study 1 items ($n=90$ across `attr_swap` and `key_value_lookup`; uniform chance `19.8%`), `I-Idx` amplifies late-layer target routing to **`37.1%` peak** (`0.70–0.95` depth), while `PosGap(+1024)` suppresses it by **`-13.3 pp` peak**. Per-instance target-share gains $\Delta p_{k^*,i}$ track behavioral wins (`+1.37 pp` on `Interleaved-Only` wins vs. `-0.30 pp` on `Batched-Only` wins). By contrast, `SmolVLM2-2.2B` displays heavy last-image recency bias ($p_N = 36.2\%$ vs. $p_{k^*} = 21.7\%$).
- **Resolution of `LLaVA-Interleave-7B`'s `-5.8 pp` anomaly:** The strict parser audit revealed that batched `LLaVA` outputs saying *"There are no cells that differ between Grid X and Grid Y"* previously matched single-digit expected answers `X` or `Y` under legacy substring scoring. Under strict scoring, `LLaVA-Interleave-7B` shows **no synthetic drop** (`10.5%` vs. `9.5%` over $K=190$, $p = 0.79$; **`11.4%` vs. `11.4%`** on the exact $N \in \{2,4\}$ probed subset, $K=70$).

---

## Major Weakness 4 — Statistical Interpretation Overreaches, Particularly for Null Results

**Action taken (TOST equivalence, direct interactions, Holm–Bonferroni FWER, and removed SD-ratio claim):**
- **Equivalence testing (Schuirmann TOST):** Non-significance is no longer interpreted as invariance. We added cluster-level TOST with 90% cluster-bootstrap CIs at $\pm 3.0\text{ pp}$ and $\pm 5.0\text{ pp}$:
  - Supervised Study 3 CoT QLoRA (`Model A-CoT` vs. `Model B-CoT`) is **TOST-equivalent within `±3.0 pp`** both overall ($\Delta = +0.55$ pp, 90% CI `[-0.56, +1.67]` pp, $p_{\text{TOST}} = 0.00024$) and on inline operator chains ($\Delta = -0.21$ pp, 90% CI `[-1.67, +1.25]` pp, $p_{\text{TOST}} = 0.0009$).
  - `MuirBench-720` `[IMG_k]`-tagged gallery controls are **TOST-equivalent within `±5.0 pp`** across `3B`, `7B`, and `2.2B` ($p_{\text{TOST}} \in [0.0015, 0.033]$).
- **Direct subgroup interaction tests ($\Delta_{\text{inline}} - \Delta_{\text{gallery}}$):** Added two-sample cluster-label permutation tests ($p_{\text{inter}}$):
  - `Muir-720` untagged `Qwen2.5-VL-3B`: **`+12.9 pp`** (`[+6.5, +19.8]`, $p_{\text{inter}} = 0.0005$).
  - `Muir-240` untagged `LLaVA-Interleave-7B`: **`+13.7 pp`** (`[+3.8, +22.8]`, $p_{\text{inter}} = 0.0092$).
  - We also report the within-mixed-task stratified difference across the three mixed-topology `MuirBench` tasks (`Difference Spotting`, `Image-Text Matching`, `Visual Grounding`; $n_{\text{inl}}=118, n_{\text{gal}}=62$): `+6.1 pp` ($p_{\text{within}} = 0.43$), candidly noting topology–task co-variation in Limitations.
- **Multiplicity control & Study 2 moderation:** Pre-specified a **13-hypothesis primary confirmatory family** with step-down Holm–Bonferroni correction (Table A2). Pooled Study 2 inline chains (`+2.29 pp`, $p_{\text{clust}} = 0.119, p_{\text{Holm}} = 0.357$) are reported as a non-significant trend, and `svhn_arith` (`+4.17 pp`, unadjusted $p_{\text{clust}} = 0.047$) is labeled *exploratory*.
- **Removed 3-seed SD-ratio claim:** Reported sample SDs cleanly without claiming a `3×` stability benefit from `3` seeds.

---

## Major Weakness 5 — Token-Budget and Reasoning-Cost Conclusions Need Repair

**Action taken (exact BPE tokenization, conditional CoT accuracy, Oracle Text-Only controls, and within-model T4 reasoning-budget sweeps):**
- **Exact HuggingFace BPE token counts:** Replaced the `chars/3.6` heuristic with exact per-model `tokenizers.Tokenizer` BPE counts (and API-reported `candidates_tokens` for `Gemini 3.5 Flash`), explicitly distinguishing hard `max_new_tokens` caps from observed lengths:
  - Study 2 Direct QLoRA (`max_new=16`): `100%` bare integers, **`2.59 ± 0.76` BPE tokens** (digits/signs tokenize separately).
  - Study 3 CoT QLoRA (`max_new=192`): **`86.37 ± 31.95` BPE tokens** (exact **`33.35×` BPE ratio**).
- **Conditional CoT accuracy & supervision caveat:** Explicitly note that Study 3 changes both target supervision and output length. On `Model A-CoT`:
  - ID inline chains ($N_{\text{img}} \in \{3,5\}$): `92.5%` (`222/240`) exact operand extraction, **$\Pr(\text{Correct}\mid\text{Operands Exact}) = 97.3\%$**.
  - OOD inline chains ($N_{\text{img}} \in \{7,9\}$): `62.5%` (`150/240`) exact operand extraction, yet **$\Pr(\text{Correct}\mid\text{Operands Exact})$ falls to `12.0%`**, isolating multi-step arithmetic drift.
- **Lossless Oracle Text-Only controls (`0%` OCR error):** Replacing all images with ASCII ground-truth strings reproduces both phenomena: Direct yields `2.9%/2.1%` (`3B`) and `4.2%/2.1%` (`7B`), while `3B` CoT reaches `90.0%` at $N=3$ and `82.5%` at $N=5$ before dropping to `35.0%–42.5%` at $N \in \{7,9\}$—with a **`-17.5 pp` pure-text prefix-indirection cost** (`47.1%` vs. `29.6%`, $p_{\text{clust}} = 0.0001$).
- **Within-model reasoning-budget study (identical 16 GB T4 GPU):** Comparing Direct MCQ (`max_new=32`) vs. Zero-Shot CoT (`max_new=256`) on `Muir-240` within identical 4-bit weights avoids cross-system API latency confounds: `3B` CoT (`2.5×–2.8×` latency) narrows the `[IMG_k]` gap but **fails to rescue untagged prefix hoisting (`51.6%` vs. `33.1%`, `+18.6 pp`, $p_{\text{clust}} = 0.0015$)**, whereas `7B` CoT (`2.5×–3.8×` latency, with batched prompts requiring `55–70%` more CoT tokens than inline) closes *both* tagged (`57.3%` vs. `57.3%`) and untagged (`55.6%` vs. `60.5%`, $p_{\text{clust}} = 0.41$) gaps.

---

## Major Weakness 6 — Evaluation Parser Needs an Audit

**Action taken (hardened parsers + unit tests + full historical rescoring):**
- Hardened `extract_direct_number` in `core/providers/hf_probe.py` to reject sign mismatches (`-42` vs. `42`), decimals (`2.5` vs. `2`), echoed prompt indices (`Grid 1 and Grid 2`), and negations (`not 42`).
- Hardened `extract_cot_final_integer(..., allow_fallback=False)` to strictly require an explicit terminal answer marker (`Answer:`, `Final Answer =`, `The answer is`, or integer `\boxed{}`) with **no last-integer fallback**.
- Added dedicated regression tests (`tests/test_training.py`, **`24/24` passing**).
- Rescored all `20,690` historical rows: **`181 / 20,690` (`0.875%`)** decisions changed (`4/2,090` Study 1, `60/4,800` Study 2 sign flips, `77/5,760` Study 3 truncated traces, `40/8,040` Studies 4–5, and `0/1,920` on `Gemini 3.5 Flash`). **Every number, table, and figure in the revised manuscript uses strict validated scoring.**

---

## Additional Comments

- **Effective sample sizes foregrounded:** Independent item/cluster counts (`K=190`, `K=120`, `K=360`) are now reported prominently alongside total evaluations (`37,320` across `140` runs) in the Abstract, Introduction, table captions, and Appendix A.
- **Attention-probe complexity clarified:** Section 3.2 explicitly states that eager self-attention computation remains quadratic, $\mathcal{O}(N_h S^2)$ per layer, with a transient single-layer $N_h \times S \times S$ buffer freed immediately after each layer hook, while our on-GPU span reduction bounds **retained cross-layer summary storage** to $\mathcal{O}(|Q_{\text{target}}| \cdot L \cdot N_{\text{img}})$.
- **Presentation & 4-bit rationale:** Tightened the Abstract into clean narrative prose, split crowded dual rows in Table 3, promoted Table A3 to a full two-column `table*`, and explicitly documented that uniform 4-bit NF4 parity was deliberately enforced so all open-weight models (`2.2B–7B`), QLoRA adapters, and eager-attention probes run on identical 16 GB T4 hardware without cross-GPU confounds.
