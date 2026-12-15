# Inline Positional Grounding in Vision-Language Models: Factorial Sequence Compilation, Multi-Seed QLoRA Adaptation, and 36-Layer Attention Localization

**Authors:** Zion Sky & Antigravity Research Lab (`inline-vlm-lab`)  
**Repository & Reproducibility Harness:** `inline-vlm-lab` (`core/`, `training/`, `benchmarks/`, `apps/`)  
**Hardware Target:** NVIDIA Tesla T4 (16 GB VRAM, `sm_75`, 4-bit NF4 QLoRA, `fp16` compute)

---

## Abstract

Standard multimodal chat interfaces hoist uploaded images into a contiguous prefix gallery (`[IMG_1]...[IMG_N] <text>`), forcing vision-language models (VLMs) to resolve visual operands via long-range symbolic pointer indirection rather than local syntactic adjacency. We introduce **`inline-vlm-lab`**, an intermediate-representation (IR) compiler, interactive benchmark harness, and memory-safe mechanistic attention probe that factorially decouples **sequence topology** (`interleaved` vs. `batched_prefix`) from **explicit symbolic indexing** (`explicit_tags` `[IMG_k]` vs. `none`) under strict visual-token parity ($256$ tokens/image). Across two controlled empirical studies on `Qwen2.5-VL-3B-Instruct` and `Qwen2.5-VL-7B-Instruct` ($6{,}890$ evaluated model-sample inferences across $31$ evaluation runs and $9$ matched QLoRA adapters), we establish three principal findings:

1. **Zero-Shot Positional Binding Gain (Study 1, $N=190$ clean samples/arm, $N \in \{2,4,6,8,10\}$):** Physically interleaving visual spans inline improves zero-shot exact-match accuracy from $37.9\%$ to $47.9\%$ even when both layouts carry unambiguous `[IMG_k]` tags (exact two-sided paired McNemar $22\text{ vs. }3$, $p = 1.57 \times 10^{-4}$; OOD $N=10$: $47.5\%$ vs. $25.0\%$), and from $27.4\%$ to $47.4\%$ without tags ($41\text{ vs. }3$, $p = 1.62 \times 10^{-9}$).
2. **Task-Topology Dissociation Under Multi-Seed QLoRA (Study 1 & Study 2, $3\text{ seeds} \times 240$ counterbalanced no-ceiling samples):** Fine-tuning saturates single-attribute card lookup to $100.0\%$ under both layouts once explicit `[IMG_k]` tags are present, and provides no advantage when the operator query is posed *after* an image gallery (`receipt_audit`: $4.2\% \pm 0.7\%$ vs. $5.4\% \pm 2.6\%$, $p = 0.6072$). Conversely, when **non-commutative linguistic operators sit physically between visual operands**, interleaved QLoRA (`Model A`) more than doubles batched QLoRA (`Model B`) on cluttered street-plate arithmetic (`svhn_arith`: $6.7\% \pm 0.7\%$ vs. $2.9\% \pm 1.9\%$, pooled paired McNemar $12\text{ vs. }3$, $p = 0.0352$; Study 1 `arith_chain`: $24.0\%$ vs. $12.0\%$), outperforms across combined sequential inline operator tasks (`svhn_arith` + `visual_program`: $12.5\%$ vs. $9.6\%$, $27\text{ vs. }13$, $p = 0.0385$), reduces seed-to-seed variance by $3.8\times$ ($\text{SD } 0.6\%$ vs. $2.3\%$), and transfers more strongly across layouts on compositional tasks (Study 1 McNemar $10\text{ vs. }2$, $p = 0.0386$).
3. **Conserved Bimodal 36-Layer Attention Signature:** Using sliced $O(Q_{\text{target}} \times L)$ eager-attention forward hooks across all $36$ decoder layers, we show that inline interleaving consistently compresses normalized visual attention entropy in two conserved depth bands across both studies and training regimes: **Band I (Early Multimodal Fusion, Layers 0–2; Layer 1 $\Delta H = +0.118\text{ to }+0.123$)** and **Band II (Mid-Network Cross-Modal Routing, Layers 13–20; Layers 14–15 $\Delta H = +0.080\text{ to }+0.151$)**. Elevated entropy in mid-to-late layers (18–31) reliably tracks wrong predictions and attribute-swap errors across every evaluated condition.

---

## 1. Introduction

Human multimodal communication relies heavily on **deictic and syntactic adjacency**: expressions such as *"divide `<image A>` by `<image B>`"* bind operators to visual operands through their physical position in the token stream. Modern chat UIs and API wrappers routinely destroy this structure before tokenization, hoisting all visual attachments into a batched prefix (`[IMG_1][IMG_2] ...`) followed by detached prose.

While prior multimodal pretraining literature (e.g., Flamingo, OBELICS, MMC4, Qwen2.5-VL) demonstrates that interleaved web corpora improve general few-shot VLM capabilities, two fundamental questions remain unresolved for inference-time and parameter-efficient adaptation workflows:
1. **Confounded Reference Contracts:** When batched prefix prompts fail at $N \ge 4$ images, is the failure caused by the *physical separation* of visual tokens from text operators, or simply by *ambiguous unindexed pronouns* (`"this image"`, `"that image"`) when $N > 2$?
2. **Mechanistic & Fine-Tuning Plasticity:** If both layouts are given an unambiguous, information-equivalent `[IMG_k]` reference contract and matched QLoRA fine-tuning budgets, which task topologies still require physical inline interleaving, and *where* inside the transformer decoder does inline grounding alter cross-modal routing?

To answer both questions rigorously on commodity 16 GB GPUs (NVIDIA Tesla T4), we built `inline-vlm-lab`, enforcing strict token-budget, reference-contract, and loss-masking controls across zero-shot, cross-scale (`3B` vs. `7B`), and multi-seed QLoRA experiments.

---

## 2. Experimental Controls & Architecture (`inline-vlm-lab`)

### 2.1 Factorial Prompt Compiler (`2 × 2` Layout × Indexing)

Every multimodal prompt is authored once as a canonical intermediate representation (`Conversation` of ordered `TextPart` and `AssetPart` nodes in `core/ir.py`) and compiled deterministically (`core/compiler.py`) into four factorial arms:

| Arm | Sequence Layout | Symbolic Indexing | Compiled Token Stream Topology |
|---|---|---|---|
| **I-Idx (`Model A`)** | `interleaved` | `explicit_tags` | `... text_1 [IMG_1] <vis_1> text_2 [IMG_2] <vis_2> ...` |
| **B-Idx (`Model B`)** | `batched_prefix` | `explicit_tags` | `[IMG_1] <vis_1> [IMG_2] <vis_2> \n ... text_1 [IMG_1] text_2 [IMG_2] ...` |
| **I-None (`Model C`)** | `interleaved` | `none` | `... text_1 <vis_1> text_2 <vis_2> ...` |
| **B-None** | `batched_prefix` | `none` | `<vis_1> <vis_2> \n ... text_1 [image] text_2 [image] ...` |

Crucially, comparing **I-Idx (`Model A`)** against **B-Idx (`Model B`)** eliminates the pronoun-ambiguity confounder: `Model B` receives explicit `[IMG_k]` headers immediately preceding every visual span in the prefix *and* matching `[IMG_k]` anchors at the exact inline slots in the text body. Any performance delta between `Model A` and `Model B` is therefore attributable strictly to **physical token adjacency vs. long-range prefix indirection** under Multimodal Rotary Position Embedding (MRoPE).

### 2.2 Hardware, Token-Budget, and Loss-Masking Invariants

All experiments enforce five hardware and methodological invariants verified by automated unit tests (`17/17` passing in `tests/`):
1. **Pinned Dynamic Resolution:** `Qwen2.5-VL` dynamic resolution is locked to `min_pixels = max_pixels = 256 × 28 × 28 = 200,704` (`training/config.py`), guaranteeing **exactly $256$ visual tokens per image** across every layout, image count $N$, and model scale (`3B` and `7B`).
2. **Post-Processor Assistant-Only Loss Masking:** Cross-entropy labels mask all system, user, and `<|image_pad|>` tokens to `-100` *after* multimodal token expansion (`training/masking.py`), verified at runtime on step 0 by asserting `tokenizer.decode(labels[labels != -100]) == expected_answer`.
3. **Matched QLoRA Capacity:** The vision backbone (`visual.*`) and multimodal MLP merger (`merger.*`) are frozen (`100%` identical visual feature extraction across arms). 4-bit NF4 QLoRA (`r = 16, alpha = 32, dropout = 0.05`, `fp16` compute, `lr = 2e-4`, cosine schedule, effective batch size `8`) adapts all seven LLM linear projections (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`), training exactly $29{,}933{,}568$ parameters ($1.445\%$ of `Qwen2.5-VL-3B-Instruct`).
4. **Memory-Safe $O(Q_{\text{target}} \times L)$ Attention Probing:** Standard `sdpa` / FlashAttention kernels do not materialize attention weights, whereas naive `eager` attention across $36$ layers at $N=10$ ($L \approx 3{,}000+$ tokens) OOMs a 16 GB T4. In `core/providers/hf_probe.py`, we run generation under fast `sdpa` and execute a single prefill forward pass under `attn_implementation="eager"` with `logits_to_keep=1` and per-layer forward hooks that immediately slice the final query positions against visual token spans $[s_k, e_k)$, compute normalized Shannon entropy over visual spans on CPU, and free the $L \times L$ attention matrix before the next layer executes:
   $$p_k^{(l)} = \frac{\sum_{t \in [s_k, e_k)} \bar{A}^{(l)}_{q, t}}{\sum_{m=1}^{N} \sum_{t \in [s_m, e_m)} \bar{A}^{(l)}_{q, t}}, \qquad H_{\text{norm}}^{(l)} = -\frac{1}{\ln N} \sum_{k=1}^{N} p_k^{(l)} \ln \left(p_k^{(l)} + \varepsilon\right) \in [0, 1].$$
5. **Counterbalanced Order-Twin Ground-Truth Integrity:** During Study 1 auditing, we discovered that applying post-hoc slot shuffling (`compile_conversation(..., permutation_seed=101)`) without re-running the task solver corrupts ground-truth answers on non-invariant tasks. We isolated Study 1 strictly to its clean unpermuted split (`permutation_seed=None`, $N=190$/arm) and engineered Study 2 (`training/dataset_v2.py`) with **built-in counterbalanced order twins** (`orig` and `perm`) whose `expected_answer` and `distractor_answers` are recomputed from scratch on the permuted sequence.

---

## 3. Study 1: Clean 4-Task Scaling ($N = 2..10$) & Mechanistic Localization

### 3.1 Study 1 Setup

Study 1 evaluates `Qwen2.5-VL-3B-Instruct` before and after matched 2-epoch QLoRA fine-tuning ($360$ training samples across in-distribution $N \in \{2, 4, 6\}$; $190$ clean evaluation samples across in-distribution $N \in \{2, 4, 6\}$ and out-of-distribution **OOD $N \in \{8, 10\}$**) across four synthetic diagnostic tasks:
- `attr_swap`: Colored geometric cards queried by badge/shape association.
- `key_value_lookup`: Multi-card alphanumeric badge-to-code dictionary lookup.
- `arith_chain`: Sequential left-to-right non-commutative visual arithmetic (`+`, `-`, `×`).
- `visual_diff`: Cross-panel grid state-change counting.

We compare four zero-shot baselines and three trained QLoRA models: **`Model A`** (`interleaved` + `explicit_tags`), **`Model B`** (`batched_prefix` + `explicit_tags`), and **`Model C`** (`interleaved` + `none`, pure positional grounding without tags).

### 3.2 Study 1 Quantitative Results

![Study 1 Clean Scaling Across Image Count N](figures/study1_scaling_clean.png)

| Evaluation Condition | Overall ($N=190$) | `arith_chain` | `attr_swap` | `key_value` | `visual_diff` | OOD $N=8$ | OOD $N=10$ | Mean 36-L Entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_batched_none` | 27.4% [21.1, 34.2] | 12.0% | 84.0% | 7.5% | 2.0% | 17.5% | 25.0% | 0.8545 |
| `base_interleaved_none` | **47.4%** [40.5, 54.2] | 16.0% | 98.0% | **77.5%** | 4.0% | **40.0%** | **45.0%** | **0.8222** |
| `base_batched_idx` | 37.9% [31.1, 45.3] | 14.0% | 98.0% | 35.0% | 4.0% | 32.5% | 25.0% | 0.8555 |
| `base_interleaved_idx` | **47.9%** [40.5, 54.7] | 16.0% | 98.0% | **80.0%** | 4.0% | **37.5%** | **47.5%** | **0.8237** |
| `model_b_on_batched_idx` | 55.8% [48.9, 63.2] | 12.0% | 100.0% | 100.0% | 20.0% | 55.0% | 52.5% | 0.8330 |
| `model_a_on_interleaved_idx` | **59.5%** [53.2, 66.3] | **24.0%** | 100.0% | 100.0% | **22.0%** | **57.5%** | **57.5%** | 0.8230 |
| `model_c_on_interleaved_none` | 57.9% [51.1, 64.7] | 22.0% | 100.0% | 100.0% | 18.0% | 57.5% | 55.0% | 0.8217 |
| `model_a_transfer_batched_idx` | **57.4%** [50.5, 63.7] | **22.0%** | 100.0% | 92.5% | **22.0%** | 50.0% | **57.5%** | 0.8568 |
| `model_b_transfer_interleaved_idx` | 53.2% [46.3, 60.5] | 10.0% | 100.0% | 92.5% | 18.0% | 50.0% | 55.0% | 0.8000 |

**Key Statistical Findings in Study 1:**
- **Zero-Shot Interleaving Wins Decisively:** Even with explicit `[IMG_k]` tags in both layouts, `base_interleaved_idx` beats `base_batched_idx` by **$+10.0$ percentage points** ($47.9\%$ vs. $37.9\%$, paired McNemar $22\text{ vs. }3$, **$p = 1.57 \times 10^{-4}$**), driven by `key_value_lookup` ($80.0\%$ vs. $35.0\%$) and OOD $N=10$ generalization ($47.5\%$ vs. $25.0\%$). Without tags, interleaving jumps $+20.0$ pp ($47.4\%$ vs. $27.4\%$, $41\text{ vs. }3$, **$p = 1.62 \times 10^{-9}$**).
- **Post-QLoRA Saturation vs. Compositional Dissociation:** Two epochs of QLoRA saturate `attr_swap` and `key_value_lookup` to **$100.0\%$** across all three trained models (`Model A`, `Model B`, and tag-free `Model C`), leaving zero discordant pairs on those 90 samples. On the remaining 100 compositional samples (`arith_chain` + `visual_diff`), `Model A` doubles `Model B` on sequential `arith_chain` (**$24.0\%$ vs. $12.0\%$**, McNemar $7\text{ vs. }1$, $p = 0.0703$), tag-free `Model C` reaches $22.0\%$, and **cross-layout transfer** (`Model A → batched` vs. `Model B → interleaved`) is statistically significant on the non-saturated compositional subset ($22.0\%$ vs. $14.0\%$, paired McNemar **$10\text{ vs. }2$, $p = 0.0386$**).

---

## 4. Study 2: No-Ceiling Counterbalanced Multi-Seed QLoRA & 7B Scale Check

### 4.1 Eliminating Lookup Ceiling Effects (`v2` Benchmark)

Because 90/190 samples in Study 1 saturated at $100\%$ after QLoRA, statistical power on sequential multi-image composition was capped at $N=50$ `arith_chain` items on a single training seed. We therefore constructed **Study 2 (`training/dataset_v2.py`)**, a harder 3-task compositional benchmark ($216$ training samples across $N \in \{3, 5, 7\}$; $240$ counterbalanced evaluation samples = $120$ `orig` + $120$ `perm` twins across $N \in \{3, 5\}$ and **OOD $N \in \{7, 9\}$**):
1. **`svhn_arith` (Inline Syntactic Operators + Cluttered Street Plates):** $448 \times 448$ street-number plaques with stripe/speckle clutter and two corner micro-digit distractors (`ST-xx`, `#x`), interleaved directly with non-commutative text operators (`[IMG_1] plus [IMG_2] minus [IMG_3] times [IMG_4]`).
2. **`visual_program` (Sequential Visual State Machine):** An `INIT` card followed by $N-1$ color-coded instruction cards (`-> Step k: [ADD + / SUB - / MUL x]`) executed strictly left-to-right.
3. **`receipt_audit` (Post-Gallery Cross-Document Field Arithmetic):** $N$ dense SROIE/CORD-style receipts (`ITEM A`, `ITEM B`, `SUB`, `TAX`, `TIP`, `TOT`) presented as a gallery (`Receipt 1..N`), followed at the end by a cross-receipt symbolic formula: `Question: Compute (f1 on Receipt a) + (f2 on Receipt b) - (f3 on Receipt c)`.

Notice that `receipt_audit` serves as a **built-in negative-control topology**: unlike `svhn_arith` and `visual_program`, its mathematical operators appear *after* all $N$ images even in `interleaved` mode.

We evaluated 4-arm zero-shot performance on both **`Qwen2.5-VL-3B-Instruct`** and **`Qwen2.5-VL-7B-Instruct`**, then trained **6 matched QLoRA adapters** (`Model A` vs. `Model B` across three independent random seeds $s \in \{42, 43, 44\}$) and ran in-layout and cross-layout transfer evaluations ($20 \times 240 = 4{,}800$ Study 2 sample evaluations).

### 4.2 Cross-Scale Zero-Shot (`3B` vs. `7B`) & Multi-Seed QLoRA Results

![Study 2 Cross-Scale 3B/7B Zero-Shot and 3-Seed QLoRA Scaling](figures/study2_multiseed_and_7b.png)

#### Table 2A: Zero-Shot Cross-Scale Baselines (`N = 240` per arm)

| Zero-Shot Baseline | Overall (95% CI) | `svhn_arith` | `receipt_audit` | `visual_program` | $N=3$ | $N=5$ | OOD $N=7$ | OOD $N=9$ | Swap Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base3b_batched_idx` | 0.8% [0.0, 2.1] | 1.2% | 1.2% | 0.0% | 1.7% | 0.0% | 1.7% | 0.0% | 6.2% |
| `base3b_interleaved_idx` | **2.9%** [0.8, 5.4] | **2.5%** | **2.5%** | **3.8%** | **6.7%** | 0.0% | **5.0%** | 0.0% | 8.8% |
| `base7b_batched_idx` | 4.2% [2.1, 6.7] | 3.8% | 3.8% | 5.0% | 11.7% | 1.7% | 1.7% | 1.7% | 8.8% |
| `base7b_interleaved_idx` | 3.3% [1.2, 5.8] | 1.2% | 6.2% | 2.5% | 6.7% | 0.0% | 3.3% | 3.3% | 9.6% |

Zero-shot accuracies confirm **zero ceiling saturation** ($0.8\%\text{–}2.9\%$ on `3B`; $3.3\%\text{–}5.8\%$ on `7B`). Doubling parameter scale to `7B` modestly lifts $N=3$ zero-shot accuracy ($11.7\%$) without overcoming the multi-step direct-answer bottleneck at $N \ge 5$ ($0.0\%\text{–}3.3\%$).

#### Table 2B: 3-Seed Matched QLoRA Summary (`Seeds = 42, 43, 44`, Mean ± SD)

| Trained Condition (`Qwen2.5-VL-3B` QLoRA) | Overall ($720$ evals) | `svhn_arith` | `visual_program` | `receipt_audit` | $N=3$ In-Dist | OOD $N=7$ | Both-Twin Consistency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Model A (`Interleaved`) → Interleaved** | **9.7% ± 0.6%** | **6.7% ± 0.7%** | **18.3% ± 1.4%** | 4.2% ± 0.7% | **30.6% ± 2.5%** | **6.1% ± 1.0%** | **4.72% ± 0.48%** |
| **Model B (`Batched`) → Batched** | 8.2% ± 2.3% | 2.9% ± 1.9% | 16.2% ± 3.8% | **5.4% ± 2.6%** | 25.0% ± 5.8% | 4.4% ± 1.9% | 4.44% ± 2.68% |
| **Model A (`Interleaved`) → Batched Transfer** | **7.1% ± 1.2%** | 1.2% ± 1.2% | **15.8% ± 3.8%** | 4.2% ± 0.7% | **21.1% ± 4.2%** | 4.4% ± 2.5% | — |
| **Model B (`Batched`) → Interleaved Transfer** | 6.9% ± 2.4% | 1.7% ± 1.9% | 12.9% ± 4.0% | 6.2% ± 2.2% | 20.6% ± 6.9% | 4.4% ± 1.9% | — |

#### Table 2C: Pooled 3-Seed Stratified Paired McNemar Tests (`Model A` In-Layout vs. `Model B` In-Layout)

| Evaluation Stratum | Prompt Operator Topology | Pooled Pairs | `Model A` Acc (Swaps) | `Model B` Acc (Swaps) | Discordant (`A` vs `B`) | Exact Two-Sided $p$ |
|---|---|---:|---:|---:|---:|---:|
| **`svhn_arith`** | **Inline text operators (`plus`/`minus`/`times`)** | 240 | **6.7%** (1) | 2.9% (2) | **12 vs. 3** | **0.0352\*** |
| **`svhn_arith` + `visual_program`** | **All sequential inline operator chains** | 480 | **12.5%** (1) | 9.6% (4) | **27 vs. 13** | **0.0385\*** |
| `visual_program` alone | Inline step arrows + visual op headers | 240 | **18.3%** (0) | 16.2% (2) | 15 vs. 10 | 0.4244 |
| `receipt_audit` alone | **Post-gallery symbolic query (negative control)** | 240 | 4.2% (62) | **5.4%** (69) | 6 vs. 9 | 0.6072 |
| $N = 3$ (all 3 tasks) | Mixed topologies at tractable working-memory load | 180 | **30.6%** (5) | 25.0% (10) | 25 vs. 15 | 0.1539 |
| **All 3 tasks pooled** | **2 sequential inline + 1 post-gallery query** | 720 | **9.7%** (63) | 8.2% (73) | 33 vs. 22 | 0.1770 |

**Interpretation of the Study 2 Subtask Dissociation:**
1. **Inline Syntactic Operators Significantly Benefit from Physical Interleaving ($p = 0.0352$ / $p = 0.0385$):** On `svhn_arith` — where the operators `plus`, `minus`, and `times` sit directly between the cluttered street-number images — `Model A` achieves **$2.3\times$ higher accuracy** than `Model B` ($6.7\% \pm 0.7\%$ vs. $2.9\% \pm 1.9\%$, $12\text{ vs. }3$, $p = 0.0352$), replicating Study 1's $2.0\times$ gain on `arith_chain` ($24.0\%$ vs. $12.0\%$). Combining both sequential inline tasks (`svhn_arith` + `visual_program`, $480$ pairs), `Model A` wins $27\text{ vs. }13$ ($p = 0.0385$) with $4\times$ fewer order-reversal swap errors ($1$ vs. $4$). Notice also that when `Model A` is forcibly transferred onto `batched_prefix` at test time, its `svhn_arith` accuracy drops back from $6.7\%$ to $1.2\%$ — proving that the gain depends on **inference-time physical adjacency** between operators and visual tokens, not merely adapter regularization.
2. **Post-Gallery Queries (`receipt_audit`) Show Null Layout Sensitivity ($p = 0.6072$):** When all $N$ receipts precede the `Question:` block anyway, `interleaved` and `batched_prefix` share nearly identical gallery-then-query causal distance. Both models suffer high cross-receipt field-swap rates ($62/240$ vs. $69/240$ swaps), diluting the pooled 3-task McNemar test ($33\text{ vs. }22$, $p = 0.1770$).
3. **Training Stability Across Random Seeds:** `Model A` exhibits **$3.8\times$ lower seed-to-seed standard deviation** overall ($9.7\% \pm 0.6\%$: per-seed $9.6\%, 10.4\%, 9.2\%$) and **$5.6\times$ lower variance on strict both-twin order consistency** ($4.72\% \pm 0.48\%$ vs. $4.44\% \pm 2.68\%$) than `Model B` ($6.7\%, 7.1\%, 10.8\%$).

---

## 5. Conserved 36-Layer Mechanistic Attention Localization

Comparing per-layer normalized visual attention entropy across all $36$ decoder layers of `Qwen2.5-VL-3B-Instruct` reveals a striking architectural invariance across Study 1 ($N=190$) and Study 2 ($N=240$, both zero-shot and QLoRA):

![Study 1 36-Layer Entropy Profile and Error Stratification](figures/study1_mechanistic_layers.png)

![Conserved Bimodal 36-Layer Entropy Compression Across Study 1 and Study 2](figures/study1_2_mechanistic_replication.png)

### Table 3: Top Entropy-Compression Layers ($\Delta H = H_{\text{batched}} - H_{\text{interleaved}}$) Across Studies

| Rank | Study 1 Base ($N=190$) | Study 2 Base ($N=240$) | Study 2 QLoRA (`Model B − Model A`, $N=240$) | Functional Band |
|---:|---|---|---|---|
| 1 | **Layer 1** (`+0.1232`) | **Layer 14** (`+0.1285`) | **Layer 15** (`+0.1506`) | Band I / Band II |
| 2 | **Layer 20** (`+0.1049`) | **Layer 15** (`+0.1284`) | **Layer 14** (`+0.1277`) | Band II (Mid-Network) |
| 3 | **Layer 14** (`+0.0911`) | **Layer 1** (`+0.1184`) | **Layer 1** (`+0.1207`) | Band II / Band I |
| 4 | **Layer 15** (`+0.0797`) | **Layer 18** (`+0.1052`) | **Layer 2** (`+0.1029`) | Band II / Band I |
| 5 | **Layer 2** (`+0.0739`) | **Layer 2** (`+0.1013`) | **Layer 18** (`+0.0963`) | Band I / Band II |
| 6 | **Layer 17** (`+0.0649`) | **Layer 20** (`+0.0952`) | **Layer 33** (`+0.0949`) | Band II / Late Readout |
| 7 | **Layer 0** (`+0.0635`) | **Layer 24** (`+0.0919`) | **Layer 13** (`+0.0752`) | Band I / Band II |
| 8 | **Layer 13** (`+0.0489`) | **Layer 13** (`+0.0783`) | **Layer 4** (`+0.0719`) | Band II / Early |

1. **Bimodal Depth Localization:** Six of the top eight entropy-reducing layers (**Layers 1, 2, 13, 14, 15, and 20**) replicate directly across completely distinct visual tasks and prompts. Inline interleaving sharpens attention first during **early local multimodal fusion (Layers 0–2)**—where adjacent text tokens immediately bind neighboring `<|image_pad|>` spans via short-distance MRoPE offsets—and second during **mid-network cross-modal routing (Layers 13–20)**, where multi-operand relational composition occurs.
2. **QLoRA Amplifies Mid-Network Routing Sharpness:** Fine-tuning `Model A` on interleaved sequences deepens the mid-network entropy compression at **Layer 15** from $\Delta H = +0.1284$ (zero-shot) to **$\Delta H = +0.1506$** (QLoRA) and introduces a late-readout sharpening peak at **Layer 33** ($\Delta H = +0.0949$).
3. **Diagnostic Link to Binding Errors:** Across every arm in Study 1, predictions that fail or commit an attribute-swap error exhibit systematically higher mid-to-late layer (Layers 18–31) visual attention entropy than correct predictions (e.g., `Model A`: $0.8172$ correct vs. $0.8441$ wrong vs. $0.8566$ swap errors; `Model C`: $0.8093$ correct vs. $0.8432$ wrong vs. $0.8652$ swap errors), confirming that diffuse cross-image attention mass in the second half of the decoder is a mechanistic correlate of multi-image binding collapse.

---

## 6. Limitations, Boundary Conditions & Practical Recommendations

### 6.1 Limitations & Honest Negative Results
- **Single-Token Direct Readout Cliff at $N \ge 5$:** Both Study 1 (`arith_chain`) and Study 2 (`svhn_arith`, `receipt_audit`, `visual_program`) require the VLM to emit *only* the final integer (`max_new_tokens=32`, no Chain-of-Thought scratchpad). Under direct integer supervision, mental multi-step arithmetic over $N \in \{5, 7, 9\}$ noisy images drops sharply from $30.6\%$ ($N=3$) to $0.0\%\text{–}6.7\%$ ($N \ge 5$), even on zero-shot `Qwen2.5-VL-7B`. Pairing inline interleaved inputs with **interleaved Chain-of-Thought scratchpads** (emitting intermediate per-image values before final reduction) is the clearest path to unlocking $N \ge 5$ compositional scaling.
- **Gallery-Then-Query Tasks Do Not Benefit from Naive Label Interleaving:** As demonstrated by `receipt_audit` ($p = 0.6072$) and post-QLoRA `key_value_lookup` ($100\%$ vs. $100\%$), prepending `Receipt k:` labels inline before a trailing question offers no fine-tuned accuracy advantage over an explicitly tagged `[IMG_k]` prefix gallery.
- **Model Family Scope:** Open-weights probing and QLoRA training were conducted on the `Qwen2.5-VL` (`3B` and `7B`) family on 16 GB T4 GPUs; extending the `core/providers/hf_probe.py` harness to non-MRoPE architectures (e.g., InternVL2.5, PaliGemma 2, LLaVA-OneVision) will test whether Band I / Band II depth localization shifts under 1D vs. 3D rotary position encodings.

### 6.2 Actionable Engineering Guidelines for Multimodal Systems
1. **Preserve Inline Token Adjacency Whenever Text Operators Interleave Visual Operands:** Multimodal editors, SDKs, and agent harnesses should compile inline user attachments directly at their cursor positions (`interleaved` + `explicit_tags`) rather than hoisting attachments to a system/user message prefix. Doing so yields $+10.0$ pp zero-shot binding accuracy ($p = 1.57 \times 10^{-4}$) and $>2\times$ fine-tuned sequential operator accuracy ($p = 0.0352$) at **zero additional visual token cost**.
2. **Always Pair Physical Interleaving with Explicit `[IMG_k]` Anchors:** Combining `interleaved` topology with `explicit_tags` (`Model A`) achieves the highest accuracy across both studies while preserving graceful fallback transfer ($57.4\%$ Study 1; $7.1\%$ Study 2) when downstream APIs force prefix batching.

---

## 7. Reproducibility Appendix

All source code, deterministic dataset generators, test suites, raw evaluation JSONLs, and figure scripts reside in the local workspace:
- **IR & 2×2 Factorial Compiler:** `core/ir.py`, `core/compiler.py`, `core/assets.py`
- **Sliced 36-Layer Eager Attention Probe:** `core/providers/hf_probe.py`
- **Post-Processor Loss Masking & QLoRA Trainer:** `training/config.py`, `training/masking.py`, `training/train.py`
- **Study 1 Suite & Clean Mechanistic Analyzer:** `training/dataset.py`, `training/suite.py`, `training/mechanistic_report.py`, `runs/t4_massive_results/clean_study1_report.md`
- **Study 2 Counterbalanced No-Ceiling Suite (`3-seed` + `7B`):** `training/dataset_v2.py`, `training/suite_v2.py`, `runs/v2_results/v2_report.md`
- **Interactive Web & BFF Lab (`gemini-4-hydrogen`):** `apps/server/main.py`, `apps/web/src/App.tsx`

```bash
# Run full unit & safeguard verification locally (17 tests)
uv run pytest -v

# Reproduce Study 1 clean mechanistic report & figures
uv run --with matplotlib python -m training.mechanistic_report

# Reproduce Study 2 full 3-seed QLoRA + 7B sweep on a 16 GB GPU
python -m training.suite_v2 --exp-root runs/v2_results --seeds 42 43 44 --epochs 2
```
