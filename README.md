# inline-vlm-lab

**Does putting images inline where they belong actually change how a Vision-Language Model thinks?**

Standard multimodal chat interfaces strip uploaded images out of your sentence and hoist them into a batched gallery at the top of the prompt (`[IMG_1]...[IMG_N] <text>`). `inline-vlm-lab` is a controlled factorial benchmark, multi-seed QLoRA training suite, and 36-layer attention-probing harness built to test whether **physical inline token adjacency** gives VLMs an inductive bias beyond explicit `[IMG_k]` reference tags.

Across **6,890 model-sample evaluations**, **9 QLoRA adapters**, and **2 model scales** (`Qwen2.5-VL-3B` & `7B`), we find that inline placement isn't just a UX preference—it measurably sharpens cross-modal attention in two conserved decoder depth bands and improves sequential visual reasoning.

![Conserved Bimodal 36-Layer Entropy Compression Across Study 1 and Study 2](paper/figures/study1_2_mechanistic_replication.png)

---

## Key Findings (TL;DR)

| Experiment / Comparison | Batched Prefix | Inline Interleaved | Takeaway |
|---|---:|---:|---|
| **Zero-Shot w/ `[IMG_k]` Tags** (Study 1, $N=190$) | 37.9% | **47.9%** | **+10.0 pp** ($p = 1.57 \times 10^{-4}$); OOD $N=10$: **47.5%** vs. 25.0% |
| **Zero-Shot, No Tags** (Study 1, $N=190$) | 27.4% | **47.4%** | **+20.0 pp** ($p = 1.62 \times 10^{-9}$); inline doesn't need index labels |
| **3-Seed QLoRA: Inline Operators** (`svhn_arith`, $N=3..9$) | 2.9% ± 1.9% | **6.7% ± 0.7%** | **$2.3\times$ higher accuracy**, $3.8\times$ lower seed variance |
| **3-Seed QLoRA: Negative Control** (`receipt_audit`) | **5.4% ± 2.6%** | 4.2% ± 0.7% | **Null effect** when the query sits *after* all $N$ images anyway |
| **Cross-Layout Transfer** (Study 1 Compositional) | 53.2% (`B → Inline`) | **57.4%** (`A → Batched`) | Inline-trained models transfer to batched better than vice versa ($p = 0.0386$) |

### The 3 Big Takeaways
1. **Zero-shot interleaving eliminates tag fragility:** Stripping `[IMG_k]` labels wrecks batched prompts (`37.9%` → `27.4%`) while leaving inline prompts untouched (`47.9%` vs. `47.4%`).
2. **Task-topology dissociation:** Inline QLoRA wins when **non-commutative text operators sit physically between visual operands** (`arith_chain`, `svhn_arith`, `visual_program`). When the question is posed *after* all images (`receipt_audit`), interleaving gives zero advantage. Forcing an inline-trained model onto a batched layout at test time collapses its `svhn_arith` score (`6.7%` → `1.2%`), confirming the gain requires test-time physical adjacency.
3. **Conserved bimodal 36-layer mechanism:** Across two completely independent task suites, **6 of the top 8 entropy-compression layers (`Layers 1, 2, 13, 14, 15, 20`) replicate identically**:
   - **Band I (Early Local Fusion, Layers 0–2):** `Layer 1` drops visual attention entropy by $\Delta H = +0.118\text{ to }+0.123$.
   - **Band II (Mid-Network Routing, Layers 13–20):** `Layers 14–15` drop entropy by $\Delta H = +0.080\text{ to }+0.151$.
   - **Errors track entropy:** Across Layers 18–31, wrong predictions and attribute-swap errors consistently carry higher visual attention entropy than correct predictions.

---

## Architecture & Factorial Compiler

`core/compiler.py` compiles a single canonical multimodal IR (`Ordered TextPart + AssetPart`) into matched layout arms with **exact visual-token parity** (every image pinned to `256` visual tokens via `min_pixels = max_pixels = 200,704`):

```mermaid
flowchart LR
    IR["Canonical Multimodal IR<br/>(Ordered TextPart + AssetPart)"] --> COMP["2x2 Factorial Compiler<br/>(256 pinned visual tokens/img)"]
    COMP --> A["Model A: Interleaved + [IMG_k]<br/>text_1 [IMG_1] &lt;vis_1&gt; op [IMG_2] &lt;vis_2&gt;"]
    COMP --> B["Model B: Batched Prefix + [IMG_k]<br/>[IMG_1] &lt;vis_1&gt; [IMG_2] &lt;vis_2&gt; + text_1 [IMG_1] op [IMG_2]"]
    COMP --> C["Model C: Interleaved + No Tags<br/>text_1 &lt;vis_1&gt; op &lt;vis_2&gt;"]
    A & B & C --> DEC["Qwen2.5-VL Decoder (36 Layers)<br/>Band I: L0-L2 Early Fusion<br/>Band II: L13-L20 Cross-Modal Routing"]
```

---

## Engineering Highlights

Built to run reproducibly on a single **16 GB Tesla T4**:
- **Zero-OOM 36-Layer Attention Probing (`core/providers/hf_probe.py`):** Runs generation under `sdpa`, then executes a single `eager` prefill pass (`logits_to_keep=1`) that slices query-to-visual-span weights per layer onto CPU and frees the $L \times L$ attention tensor immediately—probing up to $N=10$ images in 16 GB VRAM.
- **Post-Processor Assistant-Only Masking (`training/masking.py`):** Constructs `-100` cross-entropy masks *after* `<|image_pad|>` expansion and asserts exact tokenizer decode alignment on batch 0.
- **Matched QLoRA Capacity (`training/train.py`):** Freezes `visual.*` and `merger.*` and adapts all 7 LLM linear projections (`r=16, alpha=32`, 4-bit NF4, `29.9M` trainable params = `1.445%`).
- **Counterbalanced Order-Twin Integrity (`training/dataset_v2.py`):** Study 2 generates paired `orig` and `perm` order twins with ground-truth answers recomputed from scratch to prevent label-corruption leakage.

---

## Repository Structure

```text
inline-vlm-lab/
├── core/
│   ├── compiler.py            # 2x2 factorial sequence compiler (inline vs. batched, tags vs. none)
│   └── providers/
│       └── hf_probe.py        # Sliced O(Q x L) eager attention entropy probe
├── training/
│   ├── config.py              # Pinned 256-token visual resolution & QLoRA config
│   ├── masking.py             # Post-expansion assistant-only loss masking
│   ├── dataset_v2.py          # Study 2 counterbalanced twin generator (svhn_arith, visual_program, receipt_audit)
│   ├── suite_v2.py            # Multi-seed evaluation & McNemar test runner
│   └── train.py               # 4-bit NF4 QLoRA training loop
├── runs/
│   ├── t4_massive_results/    # Study 1 clean N=190 reports & logs
│   └── v2_results/            # Study 2 3-seed & 7B cross-scale reports
└── paper/
    ├── figures/               # Scaling & 36-layer mechanistic plots
    └── inline_positional_grounding.md  # Full technical write-up
```

---

## Quickstart

```bash
# 1. Install dependencies & run verification tests
uv sync --extra dev
uv run pytest -v

# 2. Regenerate Study 1 clean 36-layer mechanistic report & figures
uv run --with matplotlib python -m training.mechanistic_report

# 3. Run Study 2 full 3-seed QLoRA + Qwen2.5-VL-7B sweep on a 16 GB GPU (e.g., Colab T4)
python -m training.suite_v2 --exp-root runs/v2_results --seeds 42 43 44 --epochs 2
```

---

## Practical Takeaway for Multimodal UIs

Multimodal chat interfaces and agent SDKs should preserve **cursor-inline image placement paired with explicit `[IMG_k]` anchors** (`interleaved` + `explicit_tags`). It delivers `+10 pp` zero-shot accuracy and `>2x` fine-tuned inline operator accuracy at **zero extra visual token cost**, while degrading gracefully if downstream APIs enforce prefix batching.

## Full Report

See [`paper/inline_positional_grounding.md`](paper/inline_positional_grounding.md) for full per-task tables, Study 1 & Study 2 scaling plots, and complete 36-layer entropy breakdowns.
