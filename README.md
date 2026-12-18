# inline-vlm-lab

**When Does Image Interleaving Help? A Controlled Study of Layout, Indexing, and Reasoning in Vision–Language Models**

Standard multimodal chat UIs, SDK wrappers, and even official HuggingFace `chat_template`s routinely strip user-placed inline images out of their clauses and hoist them into a contiguous prefix gallery (`[IMG_1]...[IMG_k] <text>`). **`inline-vlm-lab`** is a layout-agnostic Intermediate Representation (IR) prompt compiler, multi-seed QLoRA training suite, MRoPE position-ID intervention harness, and sliced eager-attention probe built to factorially decouple **sequence layout** (`interleaved`, `batched_prefix`, `batched_suffix`), **symbolic indexing** (`explicit_tags` `[IMG_k]` vs. `none`), and **verbalized reasoning budgets** (`direct` vs. `CoT`).

Across **6 empirical studies and mechanistic suites** (**`37,320` clean model-sample evaluations** across **`140` evaluation runs**, **`15` matched QLoRA adapters**, and **`5` multimodal models**: `Qwen2.5-VL-3B`, `Qwen2.5-VL-7B`, `SmolVLM2-2.2B`, `LLaVA-Interleave-7B`, and `Gemini 3.5 Flash`)—evaluated over **$K = 190$** independent synthetic multi-image problems (Studies 1 & 4), **$K = 120$** unique base problems ($n = 240$ counterbalanced twins; Studies 2 & 3 + Oracle controls), **$K = 120$** real-world `MuirBench` counterpart pairs ($n = 240$; Study 5 + Within-Model Reasoning-Budget study), and **$K = 360$** high-power `MuirBench` counterpart pairs ($n = 720$; Expanded Study 5b)—we show that **interleaving materially improves performance without explicit indexing, and on smaller (`3B`) models retains a statistically significant advantage even after `[IMG_k]` indexing on both synthetic and real-world inline tasks, whereas `7B+` scale or verbalized CoT scratchpads combined with indexing attenuate layout sensitivity at a `2.5×–3.8×` latency and `33.3×` BPE output-token cost**.

- **Compiled Conference Paper (PDF):** [`paper/latex/main.pdf`](paper/latex/main.pdf) ([Double-Blind Anonymous PDF](paper/latex/main_anonymous.pdf), [LaTeX source](paper/latex/main.tex), [BibTeX](paper/latex/references.bib))
- **Full Technical Markdown Manuscript:** [`paper/inline_positional_grounding.md`](paper/inline_positional_grounding.md)
- **Single Source of Truth Statistics (Strict Validated Parsers, Exact BPE Tokens, Cluster Permutations, Schuirmann TOST, Interactions, & Holm–Bonferroni):** [`runs/master_stats.json`](runs/master_stats.json)

![Accuracy vs. Exact Tokenizer Output Length and Within-Model Direct vs. CoT Reasoning on MuirBench](paper/figures/fig4_three_regime_synthesis.png)

---

## Headline Empirical & Mechanistic Findings (Strict Validated Rescoring)

| Setting & Study ($K$ Independent Clusters) | Model / Intervention | Batched Gallery | Inline Interleaved | Statistical Inference ($p_{\text{clust}}$, Holm–Bonferroni $p_{\text{Holm}}$, TOST, or Interaction) |
|---|---|---:|---:|---|
| **Setting 1 · Zero-Shot Untagged** (Study 1, $K=190$) | `Qwen2.5-VL-3B` | 26.8% | **47.4%** | **+20.5 pp** ($42:3$, $p = 8.65 \times 10^{-10}$, **$p_{\text{Holm}} < 10^{-6}$**) |
| **Setting 1 · Zero-Shot `[IMG_k]`** (Study 1, $K=190$) | `Qwen2.5-VL-3B` | 37.4% | **47.9%** | **+10.5 pp** ($23:3$, $p = 8.80 \times 10^{-5}$, **$p_{\text{Holm}} = 9.7 \times 10^{-4}$**) |
| **Mechanistic · Pure MRoPE Boundary PosGap** ($K=190$) | `Qwen2.5-VL-3B` (`I-Idx`, identical `input_ids` & causal mask) | 36.3% (`+256`) / 26.3% (`+1024`) | **48.4%** ($\Delta_{\text{pos}}=0$) | **-12.1 pp** at `+256` ($p = 1.55 \times 10^{-6}$) and **-22.1 pp** at `+1024` ($p = 1.31 \times 10^{-10}$, **$p_{\text{Holm}} < 10^{-6}$**) |
| **Mechanistic · Causal Flow (`B-Suf` vs `B-Pre`)** ($K=190$) | `Qwen2.5-VL-3B` (`Text -> Imgs` vs `Imgs -> Text`) | 37.4% (`B-Pre`) | **44.2%** (`B-Suf`) | **+6.8 pp** from leftward causal instruction access ($p = 0.0146$); untagged **+9.5 pp** (`35.8%` vs `26.3%`, $p = 1.2 \times 10^{-4}$) |
| **Setting 1 · Expanded `MuirBench` Untagged Inline** ($n=358, K=179$) | `Qwen2.5-VL-3B` ($n=720$ total) | 32.7% | **48.6%** | **+15.9 pp** ($p_{\text{clust}} = 0.0001$, **$p_{\text{Holm}} = 0.001$**); **Interaction $\Delta_{\text{inl}} - \Delta_{\text{gal}} = +12.9\text{ pp}$ ($p = 0.0005$)** |
| **Setting 1 · Expanded `MuirBench` `[IMG_k]` Inline** ($n=358, K=179$) | `Qwen2.5-VL-3B` ($n=720$ total) | 43.9% | **50.8%** | **+7.0 pp** (`[+2.2, +11.7]` pp, $p_{\text{clust}} = 0.0077$, **$p_{\text{Holm}} = 0.0385$**); Gallery TOST $\pm 5\text{ pp}$ $p = 0.011$ |
| **Setting 1 · `LLaVA-Interleave-7B` HF Template Fix** ($n=124, K=62$) | `LLaVA-Interleave-7B` (`none`) | 24.2% (HF hoist) | **38.7%** (ChatML fix) | **+14.5 pp** ($p_{\text{clust}} = 0.0025$, **$p_{\text{Holm}} = 0.020$**); **Interaction $\Delta_{\text{inl}} - \Delta_{\text{gal}} = +13.7\text{ pp}$ ($p = 0.0092$)** |
| **Setting 2 · Direct Zero-Scratchpad QLoRA** ($n=480, K=80$) | `Qwen2.5-VL-3B` (`2.59` BPE tok, `max_new=16`) | 8.3% ± 1.4% | **10.6% ± 0.6%** | `+2.3 pp` pooled inline ($p_{\text{clust}} = 0.119$, $p_{\text{Holm}} = 0.357$; `svhn_arith` `+4.2 pp`, unadj. $p_{\text{clust}} = 0.047$) |
| **Setting 3 · CoT Scratchpad QLoRA** ($n=720, K=120$) | `Qwen2.5-VL-3B` (`86.4` BPE tok, `33.3×` tokens) | 65.4% ± 1.1% | **66.0% ± 0.2%** | **TOST equivalent within $\pm 3.0\text{ pp}$** ($p_{\text{TOST}} = 0.00024$; inline ops $\Delta = -0.2\text{ pp}$, $p_{\text{TOST}} = 0.0009$) |
| **Setting 3 · CoT Test-Layout Receipt Headers** ($n=480, K=40$) | All 6 CoT QLoRA Adapters | 97.1% (`466/480`) | **100.0% (`480/480`)** | **+2.9 pp** (`0` observed swaps inline; $9:0$ discordant clusters, $p_{\text{clust}} = 0.0039$, **$p_{\text{Holm}} = 0.0234$**) |
| **Within-Model `MuirBench` CoT vs. Direct** ($n=124, K=62$) | `Qwen2.5-VL-3B` vs. `7B` (identical T4 GPU) | `3B` CoT `B-None`: 33.1% / `7B`: **60.5%** | `3B` CoT `I-None`: **51.6%** / `7B`: 55.6% | `3B` CoT narrows `[IMG_k]` gap (`+2.4 pp`) but NOT untagged (`+18.6 pp`, $p_{\text{clust}}=0.0015$); `7B` CoT closes both at `2.5×–3.8×` latency |

![Real-World MuirBench Topological Dissociation (n=240) and High-Power Expanded MuirBench (n=720)](paper/figures/fig3_muirbench_realworld_dissociation.png)

---

## Core Contributions

1. **Controlled Empirical Framework & High-Power Natural-Image Evidence ($n=720$):** Disentangles layout, explicit `[IMG_k]` indexing, verbalized reasoning budgets, and model scale across `37,320` evaluations. Scaling `MuirBench` $3\times$ to $n=720$ ($K=360$ pairs) establishes that `Qwen2.5-VL-3B` retains a significant **`+7.0 pp` inline-task advantage even after explicit `[IMG_k]` tagging** ($p_{\text{clust}} = 0.0077, p_{\text{Holm}} = 0.0385$), whereas `Qwen2.5-VL-7B` (`-0.3 pp`) resolves tagged indirection directly.
2. **Causal Decomposition of Rotary Distance vs. Leftward Instruction Flow:** Injecting controlled MRoPE boundary position gaps ($\Delta_{\text{pos}} \in \{+256, +1024\}$) into `I-Idx` while holding `input_ids`, causal attention mask, single labels, and 2D patch geometry 100% invariant degrades accuracy monotonically (`48.4% -> 36.3% -> 26.3%`, $p = 1.31 \times 10^{-10}$) and collapses deep-layer queried target-image attention share by `-13.3 pp` peak, while comparing `batched_suffix` (`Text -> Gallery`, `44.2%`) against `batched_prefix` (`Gallery -> Text`, `37.4%`, $p = 0.0146$) isolates leftward causal instruction availability.
3. **Target-Image Attention Grounding, Unnormalized Visual Mass, & Validated Parser Audit:** Goes beyond image-span entropy to measure attention mass on the **queried target image $k^*$**, showing `51%–86%` higher total unnormalized visual attention mass inline across all four open-weight models and demonstrating via a 20,690-row strict parser audit (`0.875%` changed decisions) that `LLaVA-Interleave-7B`'s apparent `-5.8 pp` synthetic anomaly was a legacy substring-matching artifact (`10.5%` vs. `9.5%` under strict scoring, $p=0.79$; `11.4%` vs. `11.4%` on the matched $N \in \{2,4\}$ probed subset).
4. **Exact BPE Token Accounting, Oracle Text-Only Controls, & Within-Model Reasoning Budgets:** Replaces character heuristics with exact HuggingFace BPE token counts (`86.4` vs. `2.59` BPE tokens = `33.3×`), pairs conditional CoT accuracy ($\Pr(\text{Correct}\mid\text{Operands Exact}) = 97.3\%$ ID vs. $12.0\%$ OOD) with lossless **Oracle-Operand Text-Only** controls (`2.9%` Direct; `47.1%` inline vs. `29.6%` prefix CoT), and measures within-model Direct vs. CoT latency and layout sensitivity on identical T4 hardware.

---

## Reproducibility Quickstart

```bash
# 1. Install dependencies & run all 24 unit, parser, PosGap, TOST, interaction, and Holm tests
uv sync --extra dev
uv run pytest -v

# 2. Recompute unified statistics (runs/master_stats.json) & regenerate all 300-DPI PNG/PDF figures
uv run --with matplotlib --with tokenizers python -m training.master_analysis

# 3. Reproduce GPU suites on a single 16 GB GPU (e.g., NVIDIA Tesla T4)
python -m training.suite_v2 --exp-root runs/v2_results --seeds 42 43 44 --epochs 2
python -m training.suite_v3_cot --exp-root runs/v3_cot_results --seeds 42 43 44 --epochs 2
python -m training.suite_v4_v5 --exp-root runs/v4_v5_results --muir-per-task 20
python -m training.suite_v6_revision --exp-root runs/v6_revision_results --muir-expanded-per-task 60
```
