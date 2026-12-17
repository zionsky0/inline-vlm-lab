# inline-vlm-lab

**When does physical inline image interleaving actually matter in Vision-Language Models?**

Standard multimodal chat UIs, SDK wrappers, and even official HuggingFace `chat_template`s strip user-placed inline images out of their sentences and hoist them into a contiguous prefix gallery (`[IMG_1]...[IMG_k] <text>`). **`inline-vlm-lab`** is a layout-agnostic Intermediate Representation (IR) prompt compiler, multi-seed QLoRA training suite, and memory-safe $\mathcal{O}(|Q_{\text{target}}| \cdot L)$ layer-by-layer attention-probing harness built to factorially decouple **sequence topology** (`interleaved` vs. `batched_prefix`) from **symbolic indexing** (`explicit_tags` `[IMG_k]` vs. `none`).

Across **5 empirical studies**, **20,690 clean model-sample evaluations**, **91 evaluation runs**, **15 matched QLoRA adapters** (`3` Study 1 + `6` Study 2 + `6` Study 3), and **5 multimodal models** (`Qwen2.5-VL-3B`, `Qwen2.5-VL-7B`, `SmolVLM2-2.2B`, `LLaVA-Interleave-7B`, and `Gemini 3.5 Flash`), we establish a predictive **Three-Regime Boundary Law** for multimodal interleaving, cross-architecture 1D-RoPE vs. 3D-MRoPE depth localization, and real-world topological dissociation on 12-task `MuirBench`.

- **Compiled Conference Paper (PDF):** [`paper/latex/main.pdf`](paper/latex/main.pdf) ([LaTeX source](paper/latex/main.tex), [BibTeX](paper/latex/references.bib))
- **Full Technical Markdown Manuscript:** [`paper/inline_positional_grounding.md`](paper/inline_positional_grounding.md)
- **Single Source of Truth Statistics (McNemar + Cluster Permutation & Bootstrap CIs):** [`runs/master_stats.json`](runs/master_stats.json)

![Three-Regime Accuracy-Token Trade-off and Conserved 36-Layer Entropy Compression Across Domains](paper/figures/fig4_three_regime_synthesis.png)

---

## Headline Findings: The Three-Regime Boundary Law

| Regime & Study | Model / Supervision | Batched Prefix | Inline Interleaved | Paired Finding (Exact McNemar $p$ & Cluster Perm $p_{\text{clust}}$) |
|---|---|---:|---:|---|
| **Regime I · Zero-Shot Untagged** (Study 1, $n=190$) | `Qwen2.5-VL-3B` | 27.4% | **47.4%** | **+20.0 pp** ($41:3$, **$p = 1.62 \times 10^{-9}$**) |
| **Regime I · Zero-Shot `[IMG_k]`** (Study 1, $n=190$) | `Qwen2.5-VL-3B` | 37.9% | **47.9%** | **+10.0 pp** ($22:3$, **$p = 1.57 \times 10^{-4}$**; OOD $N_{\text{img}}=10$: **47.5%** vs. 25.0%) |
| **Regime I · Zero-Shot CoT Untagged** (Study 3, $n=240$) | `Qwen2.5-VL-3B` / `7B` | 17.1% / 53.3% | **38.3% / 62.1%** | **+21.3 pp** ($p = 5.19 \times 10^{-9}$, $p_{\text{clust}} = 2 \times 10^{-5}$) / **+8.8 pp** ($p = 0.020$, receipts **+27.5 pp**) |
| **Regime I · Real-World `MuirBench` Inline Tasks** ($n=124$) | `Qwen2.5-VL-3B` (`none`) | 32.3% | **49.2%** | **+16.9 pp** ($p = 0.0011$, **$p_{\text{clust}} = 0.0020$**; Gallery controls $n=116$: $p_{\text{clust}} = 0.21$) |
| **Regime I · Real-World `MuirBench` HF Bug Fix** ($n=124$) | `LLaVA-Interleave-7B` (`none`) | 24.2% (HF hoist) | **38.7%** (ChatML fix) | **+14.5 pp** ($p = 0.0039$, **$p_{\text{clust}} = 0.0024$**; Gallery controls $n=116$: **34.5% vs. 33.6%, $p_{\text{clust}} = 1.00$**) |
| **Regime II · 1-Token Direct QLoRA** (Study 2, `3 seeds`) | `Qwen2.5-VL-3B` (`inline_ops`) | 9.6% ± 2.6% | **12.5% ± 0.6%** | **+2.9 pp** across inline chains ($p = 0.0385$, **$p_{\text{clust}} = 0.0472$**); `svhn_arith` **+3.8 pp** (`6.7%` vs. `2.9%`); $3.6\times$ lower seed SD |
| **Regime III · CoT Scratchpad QLoRA** (Study 3, `3 seeds`) | `Qwen2.5-VL-3B` ($\sim 35$ tok) | 67.6% ± 1.3% | **68.3% ± 0.4%** | **$7.0\times$ leap** over Study 2 ($93.3\%$ at $N_{\text{img}}=5$); symbolic dereferencing equalizes inline ops ($p_{\text{clust}}=1.00$) |
| **Regime III · CoT Test-Layout Receipt Binding** ($n=480$) | All 6 CoT QLoRA Adapters | 97.1% (`466/480`) | **100.0% (`480/480`)** | Inline `Receipt k:` test headers eliminate cross-receipt swaps ($p = 1.22 \times 10^{-4}$, **$p_{\text{clust}} = 0.0039$**) |
| **Regime III · Frontier CoT `2×2` Sweep** (Study 3, $n=240$/arm) | `Gemini 3.5 Flash` | 85.0% (`B-Idx`) / 81.2% (`B-None`) | **83.8% (`I-Idx`) / 81.2% (`I-None`)** | Regime III invariance ($p_{\text{clust}} \ge 0.69$); `[IMG_k]` tags lift `svhn_arith` **+8.8 pp** (`88.8%` vs. `80.0%`) & $N_{\text{img}}=9$ **+8.3 pp** |
| **Regime III · Frontier Real-World `MuirBench`** (Study 5, $n=240$/arm) | `Gemini 3.5 Flash` ($\sim 5\,\text{s}$ thinking) | 80.4% (`B-Idx`) / 81.7% (`B-None`) | **80.8% (`I-Idx`) / 80.0% (`I-None`)** | Internal thinking tokens buy layout invariance ($p_{\text{clust}} \ge 0.34$) at $\sim 30\times$ higher latency than single-pass Regime I |

![Real-World MuirBench Topological Dissociation and 4-Architecture Layer-Entropy Compression](paper/figures/fig3_muirbench_realworld_dissociation.png)

---

## Four Core Contributions

1. **Three-Regime Boundary Law:** Reconciles when physical interleaving yields large accuracy gains at zero token cost (**Regime I**: unindexed/zero-shot UIs and real-world inline `MuirBench`), when it provides a modest but consistent fine-tuned advantage near the single-token working-memory floor (**Regime II**: direct-readout QLoRA on inline operators, $+2.9$ pp, $p_{\text{clust}} = 0.0472$, $3.6\times$ lower seed SD), and when verbalized `[IMG_k]` operand scratchpads absorb operator distance at a $\sim 35\times$ output-token cost while still relying on inline headers for multi-document grounding (**Regime III**: $p_{\text{clust}} = 0.0039$).
2. **Cross-Architecture 1D-RoPE vs. 3D-MRoPE Probing (Study 4):** Demonstrates universal cross-image attention-entropy compression across `Qwen2.5-VL-3B` (36L, 3D MRoPE), `Qwen2.5-VL-7B` (28L, 3D MRoPE), `SmolVLM2-2.2B` (24L, 1D RoPE + $81$-tok/img pixel-shuffle), and `LLaVA-Interleave-7B` (32L, 1D RoPE + $729$-tok/img patch MLP), contrasting sharp 3D-MRoPE **Band I (`0–10%` depth) + Band II (`35–60%` depth)** bimodality against `SmolVLM2`'s broad `0–33%` 1D-RoPE early plateau.
3. **Production HuggingFace Template Bug Discovery:** Our runtime `input_ids` visual-span topology guard (`core/providers/vlm_probe.py`) uncovered a silent prefix-hoisting Jinja loop in `llava-hf/llava-interleave-qwen-7b-hf`'s bundled `chat_template` that destroys `-14.5` pp ($p = 0.0039$, $p_{\text{clust}} = 0.0024$) on inline-interleaved real-world `MuirBench` tasks (`+40.0` pp recovered on `Geographic Understanding`, `+30.0` pp on `Diagram Understanding`).
4. **Domain-Invariant 36-Layer Signature:** Across synthetic geometric cards (Study 1), synthetic street plaques & dense receipts (Study 2), Chain-of-Thought QLoRA (Study 3), and real-world `MuirBench` photographs (Study 5), `Qwen2.5-VL-3B` consistently sharpens cross-modal attention in **Band I (`0–10%` depth, Layers 0–3)** and **Band II (`35–60%` depth, Layers 13–21)**.

---

## Repository Structure

```text
inline-vlm-lab/
├── core/
│   ├── ir.py & compiler.py          # Canonical Conversation IR & 2x2 factorial prompt compiler
│   └── providers/
│       ├── hf_probe.py              # Qwen2.5-VL sliced O(|Q| x L) probe + strict Direct/CoT/MCQ parsers
│       ├── vlm_probe.py             # Cross-arch probe (Qwen2.5-VL, SmolVLM2, LLaVA-Interleave ChatML fix)
│       └── gemini.py                # Header-authenticated Frontier Gemini API provider
├── training/
│   ├── config.py & masking.py       # Pinned 256-tok visual parity & post-expansion assistant loss masking
│   ├── train.py                     # 4-bit NF4 QLoRA trainer (layout-neutral target_text supervision)
│   ├── dataset.py & suite.py        # Study 1 (4-task diagnostic scaling N_img=2..10)
│   ├── dataset_v2.py & suite_v2.py  # Study 2 (3-seed counterbalanced Direct-Readout QLoRA)
│   ├── dataset_v3_cot.py & suite_v3_cot.py  # Study 3 (1:1 paired CoT scratchpad 3-seed QLoRA + 7B)
│   ├── dataset_v5_muirbench.py & suite_v4_v5.py # Studies 4 & 5 (1D/3D-RoPE + 12-task MuirBench)
│   └── master_analysis.py           # Unified 5-study cluster-robust aggregator & PNG/PDF figure generator
├── benchmarks/
│   └── run_frontier_api.py          # Resumable async Frontier API factorial runner
├── runs/
│   ├── master_stats.json            # Single source of truth across all 20,690 clean evaluations
│   ├── t4_massive_results/          # Study 1 logs & mechanistic report
│   ├── v2_results/                  # Study 2 Direct-Readout 3-seed & 7B logs
│   ├── v3_cot_results/              # Study 3 CoT 3-seed, 7B, & complete 2x2 Gemini 3.5 Flash logs
│   └── v4_v5_results/               # Studies 4 & 5 Cross-Arch & MuirBench (open-weight + Gemini) logs
└── paper/
    ├── inline_positional_grounding.md # Full 5-study Markdown manuscript
    ├── figures/                     # 300-DPI PNG + vector PDF publication figures
    └── latex/
        ├── main.tex & references.bib  # Venue-compliant two-column conference LaTeX source (with \ifanonymous toggle)
        └── main.pdf                 # Compiled conference PDF
```

---

## Reproducibility Quickstart

```bash
# 1. Install dependencies & run all 21 unit and topology-guard tests
uv sync --extra dev
uv run pytest -v

# 2. Recompute unified 5-study statistics (runs/master_stats.json) & regenerate all PNG/PDF figures
uv run --with matplotlib python -m training.master_analysis

# 3. Reproduce GPU suites on a single 16 GB GPU (e.g., NVIDIA Tesla T4)
python -m training.suite_v2 --exp-root runs/v2_results --seeds 42 43 44 --epochs 2
python -m training.suite_v3_cot --exp-root runs/v3_cot_results --seeds 42 43 44 --epochs 2
python -m training.suite_v4_v5 --exp-root runs/v4_v5_results --muir-per-task 20
```
