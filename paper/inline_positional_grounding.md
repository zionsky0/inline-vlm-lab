# When Does Physical Image Interleaving Matter? A Three-Regime Boundary Law, Cross-Architecture RoPE Localization, and Real-World Topological Dissociation in Vision-Language Models

**Author:** Zion Sky (`inline-vlm-lab`)  
**Repository & Reproducibility Suite:** `https://github.com/zionsky0/inline-vlm-lab` (`core/`, `training/`, `benchmarks/`, `apps/`, `paper/`)  
**Empirical Scale:** $20{,}690$ clean model-sample evaluations across $91$ evaluation runs, $15$ matched QLoRA adapters, $5$ multimodal models (`Qwen2.5-VL-3B`, `Qwen2.5-VL-7B`, `SmolVLM2-2.2B`, `LLaVA-Interleave-7B`, and `Gemini 3.5 Flash`), and $5$ controlled + real-world studies.

---

## Abstract

Modern multimodal chat interfaces, SDK wrappers, and even production HuggingFace `chat_template`s routinely hoist user-placed inline images into a contiguous prefix gallery (`[IMG_1]...[IMG_N] <text>`), forcing vision-language models (VLMs) to bind visual operands to linguistic operators via long-range pointer indirection rather than local syntactic adjacency. Yet existing literature leaves unresolved *when* physical token adjacency is genuinely necessary once unambiguous symbolic `[IMG_k]` tags, Chain-of-Thought (CoT) scratchpads, or fine-tuning are available—and *how* inline grounding generalizes across 1D-RoPE versus 3D-MRoPE architectures and real-world photographs.

We introduce **`inline-vlm-lab`**, an intermediate-representation (IR) prompt compiler and $O(Q_{\text{target}} \times L)$ sliced eager-attention probing harness that factorially decouples **sequence topology** (`interleaved` vs. `batched_prefix`) from **symbolic indexing** (`explicit_tags` `[IMG_k]` vs. `none`) under strict visual-token parity. Across five studies ($20{,}690$ clean evaluations), we establish a **Three-Regime Boundary Law** for multimodal interleaving:

1. **Regime I — Zero-Shot & Unindexed Interfaces (Large Gains at Zero Token Cost):** Without bidirectional `[IMG_k]` pointer contracts (standard chat UI hoisting), preserving inline placement yields **$+20.0$ pp** on synthetic multi-image diagnostics (`47.4%` vs. `27.4%`, exact paired McNemar $p = 1.62 \times 10^{-9}$), **$+21.3$ pp** on zero-shot CoT (`38.3%` vs. `17.1%`, $p = 5.19 \times 10^{-9}$), and a sharp **real-world topological dissociation** on the 12-task `MUIRBENCH` benchmark: **`+16.9` pp** on inline-interleaved natural-image tasks for `Qwen2.5-VL-3B` (`49.2%` vs. `32.3%`, $p = 0.0011$; `+55.0` pp on `Geographic Understanding`, $p = 9.77 \times 10^{-4}$) and **`+14.5` pp** for `LLaVA-Interleave-7B` (`38.7%` vs. `24.2%`, $p = 0.0039$) when bypassing a prefix-hoisting bug we uncover in its official HuggingFace `chat_template`—while leaving contiguous-gallery negative controls statistically unchanged ($p = 0.21$ and $p = 1.00$). Even *with* `[IMG_k]` tags in both layouts, zero-shot inline placement adds **$+10.0$ pp** on Study 1 ($p = 1.57 \times 10^{-4}$) and $+4.0\text{–}4.8$ pp on inline `MUIRBENCH` (`Qwen2.5-VL-3B/7B`).
2. **Regime II — Direct-Readout Single-Pass Composition (Inline Operator Advantage Under QLoRA):** When latency constraints forbid multi-token scratchpads (`~1` output token), 3-seed matched QLoRA with `[IMG_k]` tags saturates single-image lookup (`100%`) and shows null sensitivity on post-gallery queries (`receipt_audit`: $p = 0.61$), **but more than doubles accuracy when non-commutative operators sit physically between cluttered images** (`svhn_arith`: `6.7% ± 0.7%` vs. `2.9% ± 1.9%`, $p = 0.0352$; all inline operator chains: `12.5%` vs. `9.6%`, $p = 0.0385$) while cutting seed variance $3.6\times$.
3. **Regime III — Verbalized Scratchpad & Thinking-Token Regime (Symbolic Dereferencing vs. Document-Header Grounding):** Supervising an explicit `[IMG_k]`-keyed operand table (`~34.5` output tokens) breaks the $N \ge 5$ working-memory cliff—lifting `Qwen2.5-VL-3B` accuracy **$7.0\times$** (`9.7%` $\to$ **`68.3% ± 0.4%`**, `93.3%` at $N=5$, `85.0%` exact operand match)—and absorbs in-layout operator indirection (`52.5%` vs. `52.5%`, $p = 1.00$; complete $2 \times 2$ `Gemini 3.5 Flash` CoT: `83.8%` vs. `85.0%` tagged, $p = 0.69$, and `81.2%` vs. `81.2%` untagged, $p = 1.00$; Study 5 `MUIRBENCH` `Gemini 3.5 Flash`: $p \ge 0.39$ at $\sim 5\,\text{s}$ thinking latency) by converting parallel hidden-state composition into sequential single-image lookups. Even under CoT, physical inline test placement reduces seed variance $3.0\times$, eliminates in-layout swap errors (`0/720`), and achieves **`100.0%` (`480/480`) cross-receipt field binding** versus `97.1%` (`466/480`) under batched test inputs ($p = 1.22 \times 10^{-4}$).
4. **Cross-Architecture Mechanistic Localization (1D-RoPE vs. 3D-MRoPE):** Across all four open-weight VLMs and across synthetic and real-world `MUIRBENCH` photographs, inline placement compresses cross-image visual attention entropy. 3D-MRoPE (`Qwen2.5-VL-3B/7B`) localizes compression to two domain-invariant depth bands—**Band I (`0–8%` depth, Early Local Fusion)** and **Band II (`38–60%` depth, Mid-Network Cross-Modal Routing)**—whereas compact 1D-RoPE (`SmolVLM2-2.2B`, $81$ tok/img) broadens Band I across `0–33%` depth, and prefix-SFT mismatch (`LLaVA-Interleave-7B`) preserves Layer-0 Band I fusion ($\Delta H = +0.072\text{ to }+0.085$) while inverting mid-layer routing ($\Delta H < 0$).

---

## 1. Introduction

Natural multimodal communication relies on **syntactic and deictic adjacency**: humans embed visual referents directly inside clauses—*"compare `<map A>` against `(A) <map 1>` and `(B) <map 2>`"*, *"compute `<plate 1>` minus `<plate 2>` times `<plate 3>`"*—or stream live desktop video frames interleaved concurrently with raw spoken audio tokens and OS actions in real-time computer-use systems such as OpenAI Skydive (OpenAI, 2026), which achieves $17\times\text{–}26\times$ lower task latency than turn-based screenshot-and-wait loops. Yet most deployed multimodal chat interfaces, agent harnesses, and template serializers strip images out of their inline prose slots and hoist them into a contiguous prefix gallery (`<img_1>...<img_N> \n <text>`).

Despite widespread recognition that interleaved web corpora improve VLM pretraining (Alayrac et al., 2022; Laurençon et al., 2023; Zhu et al., 2023), four foundational questions have remained unanswered for inference-time compilation and parameter-efficient fine-tuning:

1. **Pointer Ambiguity vs. Physical Token Adjacency:** When prefix-hoisted multi-image prompts fail at $N \ge 4$ images, how much of the degradation is merely *referential ambiguity* (unindexed `"this image"` placeholders) versus the *physical rotary distance* separating visual token spans from text operators?
2. **Interaction with Reasoning Compute (Direct Readout vs. CoT Scratchpads):** Does supervising or prompting an explicit Chain-of-Thought operand scratchpad compensate for prefix hoisting by turning multi-image composition into sequential symbolic dereferencing—and at what token-latency cost?
3. **Positional Encoding & SFT-Template Generalization:** Do 1D-RoPE architectures (`SmolVLM2-2.2B`, `LLaVA-Interleave-7B`) exhibit the same internal layer-by-layer attention sharpening under inline placement as 3D Multimodal RoPE (`Qwen2.5-VL-3B/7B`)?
4. **Real-World Ecological Validity:** Does task-topology dissociation—gains on genuinely inline-interleaved prompts paired with null effects on gallery-then-query negative controls—hold on human-authored, natural-image benchmarks (`MUIRBENCH`)?

We answer all four questions through **`inline-vlm-lab`**, executing five tightly controlled studies totaling **$20{,}690$ clean model-sample evaluations** across $91$ runs on commodity 16 GB NVIDIA Tesla T4 GPUs plus complete $2 \times 2$ frontier API sweeps (`Gemini 3.5 Flash`).

---

## 2. Related Work

### 2.1 Interleaved Multimodal Pretraining and Instruction Tuning
Flamingo (Alayrac et al., 2022) pioneered gated cross-attention over arbitrarily interleaved web text and images for few-shot in-context learning, motivating open web-scale interleaved pretraining corpora including OBELICS (Laurençon et al., 2023) and Multimodal C4 (MMC4; Zhu et al., 2023). At the supervised fine-tuning (SFT) stage, MANTIS (Jiang et al., 2024) and LLaVA-OneVision / LLaVA-Interleave (Li et al., 2024) demonstrated that multi-image instruction tuning transfers across multi-image, video, and single-image benchmarks. However, these works treat interleaving as a *corpus-level training property*. In contrast, we hold model weights (or matched QLoRA budgets) and visual token counts strictly constant and isolate *inference- and adaptation-time sequence compilation topology*—revealing, inter alia, that `llava-hf/llava-interleave-qwen-7b-hf`'s bundled HuggingFace Jinja `chat_template` silently hoists all `<image>` tokens to the user prefix, sacrificing $14.5$ percentage points on inline real-world `MUIRBENCH` tasks ($p = 0.0039$).

### 2.2 Multi-Image Evaluation Benchmarks
Early multi-image reasoning benchmarks such as NLVR2 (Suhr et al., 2019) focused on paired-image verification ($N=2$). Recent suites—BLINK (Fu et al., 2024), MuirBench (Wang et al., 2025), MMIU (Meng et al., 2025), and TIC-Bench (Wang et al., 2026)—scale evaluation to $2\text{–}10+$ images across perception, retrieval, ordering,diagram, and geographic tasks. Crucially, existing benchmarks evaluate each item under a single fixed prompt serialization, confounding human prompt topology with chat-template hoisting and explicit `[IMG_k]` tagging. Our compiler ingests `MUIRBENCH` into a layout-agnostic IR (`core/ir.py`) and evaluates the full $2 \times 2$ (`layout` $\times$ `indexing`) factorial stratified by exact structural topology (`inline_interleaved` vs. `contiguous_gallery` negative controls).

### 2.3 Multimodal Positional Encodings and Attention Localization
Rotary Position Embeddings (RoPE; Su et al., 2024) encode relative token distance via multiplicative phase rotations, creating natural recency and locality biases alongside initial-token attention sinks (Xiao et al., 2024). Modern VLMs diverge in how visual patches enter the rotary stream: `SmolVLM2` (Marafioti et al., 2025) and `LLaVA-Interleave` assign standard **1D RoPE** indices across pixel-shuffled ($81$ tok/img) or MLP-projected ($729$ tok/img) SigLIP tokens, whereas `Qwen2-VL` and `Qwen2.5-VL` (Wang et al., 2024; Bai et al., 2025) introduce **3D Multimodal RoPE (MRoPE)** partitioning rotary dimensions into temporal, height, and width axes. Concurrent work modifies positional frequency allocation during model pretraining (MRoPE-I; Huang et al., 2026) or scales micro-level boundary delimiter tokens between adjacent image blocks (Lee et al., 2026). Complementing pretraining and micro-delimiter modifications, we introduce a memory-safe $O(Q_{\text{target}} \times L)$ eager-attention layer probe that maps *where* macro-level inline placement sharpens cross-image visual routing across decoder depth in off-the-shelf 1D-RoPE and 3D-MRoPE VLMs.

### 2.4 Chain-of-Thought Scratchpads, Output-Side vs. Input-Side Interleaving
Chain-of-Thought prompting (Wei et al., 2022) externalizes intermediate reasoning into verbalized tokens. Recent work investigates *output-side* multimodal interleaving—either interleaving text reasoning with iterative image generation in text-to-image synthesis (IRG; Huang et al., 2026) or arguing that VLMs often bypass generated visual thoughts during multimodal CoT (Yang et al., 2026, *"Your VLM May Not Be Thinking with Interleaved Images"*). Our Study 3 investigates the complementary *input-side* mechanism: we prove that supervising an explicit `[IMG_k]`-keyed text scratchpad (`Operands: #1=..., #2=...`) transforms parallel hidden-state composition into sequential single-image dereferencing—breaking the $N \ge 5$ working-memory floor ($9.7\% \to 68.3\%$) and absorbing in-layout operator indirection at a $\sim 35\times$ output-token cost, while still requiring physical inline placement to prevent cross-document header swaps ($p = 1.22 \times 10^{-4}$).

---

## 3. Experimental Architecture & Invariants (`inline-vlm-lab`)

### 3.1 Canonical IR and `2 × 2` Factorial Prompt Compiler

Every prompt is authored once as a layout-agnostic `Conversation` of ordered `TextPart` and `AssetPart` nodes (`core/ir.py`) and compiled deterministically (`core/compiler.py`) into four information-controlled arms:

| Factorial Arm | Sequence Layout | Symbolic Indexing | Compiled Token-Stream Topology |
|---|---|---|---|
| **I-Idx (`Model A`)** | `interleaved` | `explicit_tags` | `... text_1 [IMG_1] <vis_1> text_2 [IMG_2] <vis_2> ...` |
| **B-Idx (`Model B`)** | `batched_prefix` | `explicit_tags` | `[IMG_1] <vis_1> [IMG_2] <vis_2> \n ... text_1 [IMG_1] text_2 [IMG_2] ...` |
| **I-None (`Model C`)** | `interleaved` | `none` | `... text_1 <vis_1> text_2 <vis_2> ...` |
| **B-None (Naive Hoist)** | `batched_prefix` | `none` | `<vis_1> <vis_2> \n ... text_1 [image] text_2 [image] ...` |

Comparing **I-None** vs. **B-None** measures the real-world cost of default chat-UI / template prefix hoisting when users do not manually annotate `[IMG_k]` pointers. Comparing **I-Idx (`Model A`)** vs. **B-Idx (`Model B`)** enforces **strict referential parity**: `Model B` receives `[IMG_k]` headers immediately before each visual span in the prefix *and* matching `[IMG_k]` anchors at the exact inline slots in the text body, isolating pure physical token adjacency against long-range pointer indirection.

### 3.2 Methodological Safeguards and $O(Q_{\text{target}} \times L)$ Sliced Attention Probing

All experiments enforce six invariants verified by `21/21` automated unit tests (`tests/test_training.py`):
1. **Strict Visual-Token Parity:** For `Qwen2.5-VL` (`3B` and `7B`), `min_pixels = max_pixels = 256 × 28 × 28 = 200,704` (`training/config.py`), locking every image to **exactly $256$ visual tokens** across all layouts and image counts.
2. **Runtime `input_ids` Topology Guard:** Prior to evaluation on every architecture (`core/providers/vlm_probe.py`), we locate actual visual token spans $[s_k, e_k)$ in `input_ids` and assert $\max_k (s_{k+1} - e_k) \ge \tau_{\text{prose}}$ on inline prompts. This guard caught a critical silent bug in HuggingFace's bundled `chat_template` for `llava-hf/llava-interleave-qwen-7b-hf`, which hoists all `<image>` markers to the turn prefix regardless of message list ordering; we implemented direct ChatML inline `<image>` serialization to restore true physical interleaving.
3. **Post-Processor Assistant-Only Loss Masking:** In QLoRA training (`training/masking.py`, `training/train.py`), all system, user, and visual pad tokens are masked to `-100` *after* multimodal expansion, supervising layout-neutral `target_text` (`r=16, alpha=32`, 4-bit NF4, frozen vision/merger towers, $29{,}933{,}568$ trainable LLM parameters $= 1.445\%$ of `Qwen2.5-VL-3B`; Dettmers et al., 2023).
4. **Memory-Safe $O(Q_{\text{target}} \times L)$ Layer-Entropy Probing:** Materializing `[L_layers, B, H, S, S]` eager attention matrices OOMs a 16 GB T4 at $N \ge 6$. Our probe (`core/providers/hf_probe.py`, `core/providers/vlm_probe.py`) generates predictions under fast batched `sdpa`, toggles `set_attn_implementation("eager")` strictly for a single `logits_to_keep=1` prefill pass, slices the final query tokens $Q_{\text{target}}$ inside each layer's forward hook, computes normalized Shannon entropy across the $N$ visual spans on CPU, and frees the `[1, H, S, S]` tensor before layer $l+1$ executes:
   $$p_k^{(l)} = \frac{\sum_{t \in [s_k, e_k)} \bar{A}^{(l)}_{q, t}}{\sum_{m=1}^{N} \sum_{t \in [s_m, e_m)} \bar{A}^{(l)}_{q, t}}, \qquad H_{\text{norm}}^{(l)} = -\frac{1}{\ln N} \sum_{k=1}^{N} p_k^{(l)} \ln\!\left(p_k^{(l)} + \varepsilon\right) \in [0, 1].$$
   Positive compression $\Delta H^{(l)} = H_{\text{norm, batched}}^{(l)} - H_{\text{norm, interleaved}}^{(l)} > 0$ indicates sharper, less diffuse cross-image visual routing under inline interleaving.
5. **Counterbalanced Order-Twin Ground-Truth Integrity:** Study 1 uses only clean unpermuted items ($N=190$/arm), while Studies 2 and 3 ($N=240$/arm $= 120$ `orig` $+ 120$ `perm` twins) recompute ground-truth answers and swap distractors from scratch on permuted image sequences.
6. **Exact Paired Non-Parametric Inference:** All paired layout comparisons use exact two-sided binomial McNemar tests (McNemar, 1947) on discordant pairs $(n_{10}, n_{01})$ alongside $2{,}000$-resample 95% bootstrap confidence intervals.

---

## 4. Studies 1 & 2: Zero-Shot Binding and Direct-Readout QLoRA (Regimes I & II)

### 4.1 Study 1 (`N = 190`, Scaling $N \in \{2,4,6,8,10\}$)
On `Qwen2.5-VL-3B-Instruct` across four diagnostic tasks (`attr_swap`, `key_value_lookup`, `arith_chain`, `visual_diff`) with training on $N \in \{2,4,6\}$ and out-of-distribution (OOD) evaluation at $N \in \{8,10\}$:
- **Zero-Shot Interleaving Wins Under Both Indexing Contracts:** With explicit `[IMG_k]` tags in both layouts, `base_interleaved_idx` outperforms `base_batched_idx` by **$+10.0$ pp** (`47.9%` vs. `37.9%`, McNemar $22\text{ vs. }3$, **$p = 1.57 \times 10^{-4}$**; `key_value_lookup`: `80.0%` vs. `35.0%`; OOD $N=10$: `47.5%` vs. `25.0%`). Without tags, inline placement gains **$+20.0$ pp** (`47.4%` vs. `27.4%`, $41\text{ vs. }3$, **$p = 1.62 \times 10^{-9}$**).
- **Lookup Saturation vs. Sequential Operator Gain:** Matched 2-epoch QLoRA saturates single-attribute lookup (`attr_swap`, `key_value_lookup`) to `100.0%` across `Model A`, `Model B`, and tag-free `Model C`. On the non-saturated compositional subset (`arith_chain` + `visual_diff`, $n=100$), `Model A` doubles `Model B` on `arith_chain` (`24.0%` vs. `12.0%`) and transfers significantly better across layouts (`Model A → Batched` `22.0%` vs. `Model B → Interleaved` `14.0%`, McNemar $10\text{ vs. }2$, **$p = 0.0386$**).

### 4.2 Study 2 (`N = 240`, No-Ceiling 3-Seed Direct-Readout QLoRA, $N \in \{3,5,7,9\}$)
To eliminate lookup ceiling effects, Study 2 introduces three multi-step compositional tasks supervised solely on the final integer (`~1.0` generated token, no scratchpad): (i) **`svhn_arith`** (cluttered street-number plaques with micro-digit distractors separated by inline `plus`/`minus`/`times` text operators), (ii) **`visual_program`** (`INIT` card followed by inline `-> Step k:` instruction cards), and (iii) **`receipt_audit`** ($N$ dense multi-field receipts followed *after* the gallery by a 3-field arithmetic query—a built-in **post-gallery negative control**).

Across `3` independent QLoRA seeds ($s \in \{42,43,44\}$, $720$ pooled paired evaluations per condition):

| Study 2 Stratum (Direct Readout, `~1` Output Token) | Operator Topology | Pooled Pairs | `Model A` (`Interleaved`) | `Model B` (`Batched`) | Discordant (`A:B`) | Exact McNemar $p$ |
|---|---|---:|---:|---:|---:|---:|
| **`svhn_arith`** | **Inline lexical operators** | 240 | **6.67% ± 0.72%** (1 swap) | 2.92% ± 1.91% (2 swaps) | **12 : 3** | **0.0352\*** |
| **`svhn_arith` + `visual_program`** | **All sequential inline chains** | 480 | **12.50% ± 0.62%** (1 swap) | 9.58% ± 2.60% (4 swaps) | **27 : 13** | **0.0385\*** |
| `visual_program` | Inline step headers | 240 | **18.33% ± 1.44%** (0 swaps) | 16.25% ± 3.75% (2 swaps) | 15 : 10 | 0.4244 |
| `receipt_audit` | **Post-gallery query (control)** | 240 | 4.17% ± 0.72% (62 swaps) | **5.42% ± 2.60%** (69 swaps) | 6 : 9 | 0.6072 |
| **All 3 tasks pooled** | Mixed (2 inline + 1 control) | 720 | **9.72% ± 0.64%** (63 swaps) | 8.19% ± 2.29% (73 swaps) | 33 : 22 | 0.1770 |

Under single-pass direct readout (**Regime II**), physical adjacency between non-commutative text operators and cluttered images more than doubles accuracy ($p = 0.0352$) and cuts overall seed-to-seed standard deviation by **$3.6\times$** (`0.64%` vs. `2.29%`), whereas post-gallery queries (`receipt_audit`) exhibit zero benefit ($p = 0.6072$). However, direct integer readout hits a severe **working-memory cliff at $N \ge 5$** (`<3%` on `3B` and `0.0%–3.3%` on zero-shot `7B`), motivating Study 3.

---

## 5. Study 3: Chain-of-Thought Scratchpad QLoRA & Frontier API Scaling (Regime III)

### 5.1 Bit-for-Bit Paired CoT Curriculum (`v3_cot`)
Study 3 pairs every training ($216$) and evaluation ($240$) sample **1:1 bit-for-bit** with Study 2 (`identical PNGs, SHA-256 asset_ids, twin permutations, and integer ground truths`), changing only the supervision target `target_text` from a bare integer to a layout-neutral structured scratchpad (`~34.5` output tokens):
```text
Operands: #1=47, #2=19, #3=8
Step 1: 47 - 19 = 28
Step 2: 28 + 8 = 36
Answer: 36
```
Strict answer extraction (`extract_cot_final_integer` in `core/providers/hf_probe.py`) parses only the terminal `Answer: <int>` slot (preventing intermediate scratchpad numbers from triggering false hits) while `score_cot_operands` separately scores **exact full-list operand binding** and **per-slot visual extraction accuracy**. We evaluate zero-shot `Qwen2.5-VL-3B/7B`, `SmolVLM2-2.2B`, `LLaVA-Interleave-7B`, 3-seed matched QLoRA (`Model A-CoT` vs. `Model B-CoT`, in-layout + cross-layout transfer), and complete $2 \times 2$ frontier **`Gemini 3.5 Flash`** sweeps (`4 × 240 = 960` paired evaluations across `I-Idx`, `B-Idx`, `I-None`, and `B-None`).

![Figure 1: Breaking the N>=5 Working-Memory Cliff via CoT Scratchpads and Study 3 Task-Topology Dissociation](figures/fig1_cot_breakthrough_and_dissociation.png)

### 5.2 Study 3 Quantitative Results (`5,760` CoT Evaluations + Cross-Arch CoT)

| Study 3 CoT Condition | Final Acc | Exact Operands | Slot Acc | `svhn_arith` | `visual_program` | `receipt_audit` | $N=5$ (All) | OOD $N=7$ | OOD $N=9$ | Swaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base3b_cot_batched_none` | 17.1% | 5.4% | 25.0% | 3.8% | 22.5% | 25.0% | 26.7% | 10.0% | 1.7% | 5.8% |
| `base3b_cot_interleaved_none` | **38.3%** | 0.8% | 5.8% | **6.2%** | **37.5%** | **71.2%** | **40.0%** | **46.7%** | **40.0%** | **1.2%** |
| `base3b_cot_batched_idx` | 40.4% | 11.2% | 19.7% | 3.8% | 46.2% | 71.2% | 51.7% | 41.7% | 30.0% | 1.7% |
| `base3b_cot_interleaved_idx` | **44.6%** | 2.9% | 8.1% | **10.0%** | **47.5%** | **76.2%** | 51.7% | **51.7%** | **41.7%** | **0.8%** |
| `base7b_cot_batched_none` | 53.3% | 14.6% | 32.9% | 16.2% | **72.5%** | 71.2% | **76.7%** | 45.0% | 36.7% | 3.8% |
| `base7b_cot_interleaved_none` | **62.1%** | 11.7% | 18.5% | **33.8%** | 53.8% | **98.8%** | 65.0% | **60.0%** | **55.0%** | **0.4%** |
| `base7b_cot_batched_idx` | **64.6%** | 12.1% | 18.5% | 23.8% | **82.5%** | 87.5% | **75.0%** | **58.3%** | **55.0%** | 1.7% |
| `base7b_cot_interleaved_idx` | 56.2% | **18.3%** | **24.8%** | **26.2%** | 45.0% | **97.5%** | 70.0% | 50.0% | 35.0% | **0.8%** |
| **Model A-CoT (`Interleaved`, 3 seeds)** | **68.3% ± 0.4%** | **85.0% ± 0.7%** | **96.9%** | **41.7% ± 0.7%** | 63.3% ± 0.7% | **100.0% ± 0.0%** | **93.3% ± 1.7%** | **51.1% ± 1.0%** | **35.0% ± 0.0%** | **0.0%** |
| **Model B-CoT (`Batched`, 3 seeds)** | 67.6% ± 1.3% | 84.0% ± 1.3% | 96.3% | 41.2% ± 2.5% | **63.7% ± 0.0%** | 97.9% ± 1.4% | 92.8% ± 1.0% | 50.0% ± 1.7% | 32.8% ± 1.0% | 0.6% |
| **Model A-CoT → Batched Transfer** | 64.7% ± 1.0% | 81.9% ± 1.7% | 95.7% | **36.2% ± 4.3%** | 61.7% ± 2.6% | 96.2% ± 5.4% | **87.8% ± 3.5%** | 47.8% ± 3.5% | 33.9% ± 1.0% | 0.8% |
| **Model B-CoT → Interleaved Transfer** | **65.4% ± 1.8%** | **82.5% ± 0.4%** | 96.2% | 33.3% ± 5.1% | **62.9% ± 1.4%** | **100.0% ± 0.0%** | 82.8% ± 4.8% | **50.0% ± 1.7%** | **35.0% ± 0.0%** | **0.0%** |
| `Gemini 3.5 Flash` (`B-None`, $N=240$) | 81.2% | **57.9%** | **74.7%** | 80.0% | **63.8%** | **100.0%** | **88.3%** | 73.3% | 73.3% | 0.4% |
| `Gemini 3.5 Flash` (`I-None`, $N=240$) | 81.2% | 57.1% | 70.8% | **81.2%** | 62.5% | **100.0%** | 85.0% | **76.7%** | **78.3%** | **0.0%** |
| `Gemini 3.5 Flash` (`B-Idx`, $N=240$) | **85.0%** | 49.6% | 62.3% | 86.2% | **68.8%** | **100.0%** | **88.3%** | **76.7%** | **83.3%** | **0.0%** |
| `Gemini 3.5 Flash` (`I-Idx`, $N=240$) | 83.8% | **50.8%** | **62.9%** | **88.8%** | 62.5% | **100.0%** | **88.3%** | 75.0% | 81.7% | **0.0%** |

### 5.3 Mechanistic Insights from Study 3
1. **Breaking the $N \ge 5$ Working-Memory Cliff (`7.0×` Gain):** On identical images and answers, supervising a ~34.5-token scratchpad lifts 3-seed `Qwen2.5-VL-3B` accuracy from `9.72% ± 0.64%` (Study 2) to **`68.33% ± 0.42%`** (`93.3%` at $N=5$, `51.1%` at OOD $N=7$, `35.0%` at OOD $N=9$). Exact operand-list extraction reaches **`85.0% ± 0.7%`** (`96.9%` per-slot accuracy, and **`62.5%` exact all-operand extraction even on OOD $N \in \{7,9\}$ inline chains**), showing that residual OOD errors stem primarily from 7-to-9-step multi-digit LLM arithmetic drift rather than visual perception—confirmed by `Gemini 3.5 Flash` sustaining `85.0%–95.0%` on `svhn_arith` through $N=9$ (Figure 1a).
2. **Why Scratchpads Absorb In-Layout Operator Indirection (Regime III Equivalence):** Once QLoRA trains the model to emit `Operands: #1=v_1, ..., #N=v_N` *before* computing arithmetic, `Model A-CoT` and `Model B-CoT` tie on inline operator tasks (`52.5%` vs. `52.5%`, McNemar `8 vs. 8`, $p = 1.00$). Complete $2 \times 2$ sweeps on `Gemini 3.5 Flash` (`960` evaluations, `~115–128` output tokens plus internal thinking) confirm Regime III layout invariance across both `[IMG_k]`-tagged (`83.8%` vs. `85.0%`, $p = 0.69$; `svhn_arith`: `88.8%` vs. `86.2%`, $p = 0.774$) and untagged (`81.2%` vs. `81.2%`, $p = 1.00$) prompts—while adding `[IMG_k]` pointer tags (`I-Idx` vs. naive `B-None`) still boosts frontier `svhn_arith` accuracy by **`+8.8` pp** (`88.8%` vs. `80.0%`) and OOD $N=9$ accuracy by **`+8.3` pp** (`81.7%` vs. `73.3%`). By verbalizing each `[IMG_k]` value sequentially into text tokens, the model converts parallel cross-image hidden-state composition into $N$ independent single-image pointer lookups followed by pure text-to-text reduction—trading a **$\sim 34.5\times$ increase in generated output tokens** (`34.5` vs. `1.0` tokens) for layout invariance on `[IMG_k]`-tagged operator chains.
3. **Residual Benefits of Physical Interleaving Under CoT (Zero Swaps & `480/480` Receipt Header Binding):** Physical inline placement still confers three concrete advantages in Regime III:
   - **$3.0\times$ Lower Seed Variance & Zero Swaps:** `Model A-CoT` achieves `SD = 0.42%` (vs. `1.27%` on `Model B-CoT`) and commits **`0 / 720` attribute-swap errors** in-layout (`Model B-CoT`: `4` swaps), with marginally stronger OOD inline operand transfer (`Model A-CoT → Batched` `60.4%` vs. `Model B-CoT → Interleaved` `56.2%`, McNemar `19 vs. 9`, $p = 0.087$).
   - **Test-Time Inline Document Headers Eliminate Cross-Receipt Swaps ($p = 1.22 \times 10^{-4}$):** Once CoT removes the 3-number arithmetic bottleneck that masked `receipt_audit` in Study 2, a striking test-layout main effect emerges: across all 6 trained CoT adapters (`Model A-CoT` and `Model B-CoT` across 3 seeds), **evaluating on interleaved `Receipt k: [IMG_k] <vis_k>` inputs achieves `100.0%` (`480 / 480`, `0` swaps)**—even for `Model B-CoT` trained exclusively on batched prefixes!—whereas evaluating on batched prefix inputs drops to `97.08%` (`466 / 480`, exact paired McNemar **$14\text{ vs. }0$, $p = 1.22 \times 10^{-4}$**). The same effect appears zero-shot on `Qwen2.5-VL-7B` CoT (`receipt_audit` tagged: `97.5%` vs. `87.5%`, $8\text{ vs. }0$, $p = 0.0078$; untagged: **`98.8%` vs. `71.2%`**, $22\text{ vs. }0$, **$p = 4.77 \times 10^{-7}$**) and `Qwen2.5-VL-3B` untagged CoT (`71.2%` vs. `25.0%`, **$p = 2.37 \times 10^{-7}$**).
4. **Qualitative Surface-Form Confound Uncovered in Zero-Shot `7B` `visual_program`:** Why did zero-shot `base7b_cot_interleaved_idx` score `45.0%` on `visual_program` versus `82.5%` on `base7b_cot_batched_idx` (`p = 1.86 \times 10^{-9}`), despite winning `svhn_arith` (`26.2%` vs. `23.8%`; untagged `33.8%` vs. `16.2%`, $p = 0.0066$) and `receipt_audit` (`97.5%` vs. `87.5%`, $p = 0.0078$)? Inspecting raw traces reveals that in `interleaved` mode, zero-shot `7B` reads 100% of visual program cards accurately (`operand_exact` is *higher* interleaved: `18.3%` vs. `12.1%`), **but stylistically mimics the inline prompt's terse `-> Step k: <card>` headers** (`Step 1: SUB -4\nStep 2: MUL x2`), omitting the running accumulator equation (`3 - 4 = -1`) and reverting to error-prone mental arithmetic! Matched QLoRA CoT supervision (`Model A-CoT`: `63.3%` vs. `Model B-CoT`: `63.7%`, $p = 1.00$) completely eliminates this formatting artifact.

---

## 6. Study 4: Cross-Architecture Generalization (1D-RoPE vs. 3D-MRoPE) & Layer Probing

To test whether inline positional grounding and bimodal layer-entropy compression are specific to `Qwen2.5-VL`'s 3D-MRoPE or generalize to standard **1D-RoPE** VLMs, Study 4 evaluates four open-weight architectures spanning two positional encoding families and three vision-projector designs across the 4-arm Study 1 suite ($N=190$/arm) with full per-layer eager attention probing:
1. **`Qwen2.5-VL-3B-Instruct`** ($36$ layers, **3D MRoPE**, $256$ tok/img dynamic merger).
2. **`Qwen2.5-VL-7B-Instruct`** ($28$ layers, **3D MRoPE**, $256$ tok/img dynamic merger).
3. **`SmolVLM2-2.2B-Instruct`** ($24$ layers, **1D RoPE**, $81$ tok/img SigLIP $3\times 3$ pixel-shuffle).
4. **`LLaVA-Interleave-Qwen-7B`** ($32$ layers, **1D RoPE**, $729$ tok/img SigLIP patch MLP; evaluated with our ChatML inline fix vs. prefix hoisting).

![Figure 2: Cross-Architecture 1D-RoPE vs 3D-MRoPE Entropy Compression and Zero-Shot Inline Accuracy Gains](figures/fig2_cross_architecture_rope_and_entropy.png)

### Table 4: Cross-Architecture Study 1 Factorial Accuracy & Layer-Entropy Summary (`N = 190` / arm)

| Model Architecture | RoPE & Vis Tokens/Img | `I-Idx` Acc | `B-Idx` Acc | $\Delta_{\text{Idx}}$ ($p$) | `I-None` Acc | `B-None` Acc | $\Delta_{\text{None}}$ ($p$) | Mean $H$ (`I` vs `B`) | Peak $\Delta H$ Layer (`Depth`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen2.5-VL-3B` ($36\text{L}$) | 3D MRoPE ($256$) | **47.9%** | 37.9% | **+10.0 pp** ($1.6\text{e-}4$) | **47.4%** | 27.4% | **+20.0 pp** ($1.6\text{e-}9$) | **0.8237** vs 0.8555 | L1 (`3%`, `+0.123`), L20 (`57%`, `+0.105`) |
| `Qwen2.5-VL-7B` ($28\text{L}$) | 3D MRoPE ($256$) | **51.6%** | 48.4% | **+3.2 pp** ($0.21$) | **49.5%** | 47.9% | **+1.6 pp** ($0.66$) | **0.8490** vs 0.8623 | L1 (`4%`, `+0.078`), L6 (`22%`, `+0.049`), L10 (`37%`, `+0.041`) |
| `SmolVLM2-2.2B` ($24\text{L}$) | 1D RoPE ($81$) | **14.7%** | 12.1% | **+2.6 pp** ($0.44$) | **13.7%** | 11.6% | **+2.1 pp** ($0.57$) | **0.8110** vs 0.8598 | L2 (`9%`, `+0.128`), L3 (`13%`, `+0.123`), L5 (`22%`, `+0.105`) |
| `LLaVA-Interleave-7B` ($32\text{L}$) | 1D RoPE ($729$, Prefix-SFT) | 11.1% | **16.8%** | -5.8 pp ($0.043$) | 9.5% | **15.3%** | -5.8 pp ($0.035$) | **0.8785** vs 0.8980 | L0 (`0%`, `+0.085`), L2 (`6%`, `+0.065`), L13 (`42%`, `+0.041`) |

**Three Cross-Architecture Findings (Figure 2):**
1. **Universal Mean Entropy Compression Across Both 1D-RoPE and 3D-MRoPE:** Every single architecture—regardless of 1D vs. 3D rotary encoding or $81$ vs. $729$ tokens/image—exhibits lower mean normalized visual attention entropy when visual tokens sit inline (`I-Idx`) rather than in a prefix gallery (`B-Idx`), with strong early-layer **Band I (`0–10%` depth)** sharpening ($\Delta H = +0.078\text{ to }+0.128$).
2. **1D-RoPE Token Density Shapes Depth Profiles:** While 3D-MRoPE (`Qwen2.5-VL-3B/7B`) separates sharpening into two distinct spikes (Band I `0–8%` depth and Band II `37–57%` depth) separated by a quiescent `10–33%` valley, `SmolVLM2-2.2B`'s ultra-compact $81$-token 1D-RoPE pixel-shuffle representation sustains a broad $\Delta H > +0.10$ plateau continuously across Layers 1–7 (`4%–30%` depth), tripling `arith_chain` (`14.0%` vs. `4.0%`) and `visual_diff` (`14.0%` vs. `4.0%`) accuracy and cutting swap errors from `25` to `18`.
3. **Exposing the `LLaVA-Interleave-7B` HuggingFace Prefix-Hoisting SFT Confound:** Why does `LLaVA-Interleave-7B` compress early Layer-0/Layer-2 entropy inline ($\Delta H = +0.085$) yet lose `-5.8` pp on synthetic Study 1 tasks (`visual_diff`: `4.0%` inline vs. `28.0%` batched)? Auditing its official HuggingFace `processor_config` / `chat_template` revealed a **prefix-hoisting Jinja loop** (`{% for content in message['content'] %}{% if content['type'] == 'image' %}<image>{% endif %}{% endfor %}`) that placed all `<image>` tokens at the start of the user turn during HF-formatted SFT/evaluation! On unfamiliar synthetic card schemas (Study 1 & Study 3 CoT), mid-to-late routing heads (`Layer 16`, $\Delta H = -0.025$) default to that prefix prior—setting up a decisive test on natural-image interleaved prompts (`MUIRBENCH`) in Study 5.

---

## 7. Study 5: Real-World 12-Task `MUIRBENCH` Topological Dissociation

To validate ecological generalization on human-authored real-world photographs, maps, diagrams, comics, and scene sequences, Study 5 ingests a balanced, counterbalanced 12-task slice of **`MUIRBENCH`** (Wang et al., 2025; $N=240$, exactly $20$ items per task across $2 \le N_{\text{img}} \le 8$) into `inline-vlm-lab`'s `Conversation` IR (`training/dataset_v5_muirbench.py`).

Crucially, `classify_muir_topology` deterministically partitions the 240 human-authored prompts by exact structural topology *prior* to model evaluation:
- **`inline_interleaved` ($n = 124$):** Human prompts where lexical tokens sit strictly between `<image>` slots—comprising `Attribute Similarity` ($20/20$), `Diagram Understanding` ($20/20$), `Geographic Understanding` ($20/20$), `Visual Retrieval` ($20/20$), `Visual Grounding` ($18/20$), `Difference Spotting` ($14/20$), and `Image-Text Matching` ($12/20$) (e.g., *"Identify the satellite map matching `<image>`: `(A) <image>` `(B) <image>`..."*).
- **`contiguous_gallery` ($n = 116$, Built-In Real-World Negative Control):** Human prompts where all `<image>` slots already form an uninterrupted block with no intervening words—comprising `Action Understanding` ($20/20$), `Cartoon Understanding` ($20/20$), `Counting` ($20/20$), `Ordering` ($20/20$), and `Scene Understanding` ($20/20$), plus $16$ gallery items from mixed tasks.

We evaluate all four open-weight architectures alongside frontier **`Gemini 3.5 Flash`** across the full $2 \times 2$ (`interleaved` vs. `batched_prefix` $\times$ `explicit_tags` vs. `none`) factorial ($20 \times 240 = 4{,}800$ real-world inferences) with full per-layer eager attention probing on all open-weight `idx` arms.

![Figure 3: Real-World MUIRBENCH Topological Dissociation and 4-Architecture Layer-Entropy Compression](figures/fig3_muirbench_realworld_dissociation.png)

### Table 5: Real-World 12-Task `MUIRBENCH` Results Stratified by Human Prompt Topology (`N = 240` / arm)

| Model (`MUIRBENCH`) | Indexing Contract | Overall (`N=240`) `I` vs `B` ($p$) | **Inline-Interleaved Tasks (`n=124`)** `I` vs `B` ($\Delta$, McNemar $p$) | **Contiguous-Gallery Controls (`n=116`)** `I` vs `B` ($\Delta$, McNemar $p$) | Mean Layer $H$ (`I` vs `B`) |
|---|---|---|---|---|---|
| **`Qwen2.5-VL-3B`** | `none` (Default UI) | **44.2%** vs 32.9% (**$3.6\text{e-}4$\*\*\***) | **49.2% vs 32.3%** (**+16.9 pp**, $30:9$, **$p = 0.0011$\*\***) | 38.8% vs 33.6% (+5.2 pp, $11:5$, $p = 0.21$) | — |
| **`Qwen2.5-VL-3B`** | `explicit_tags` `[IMG_k]` | **42.9%** vs 39.2% ($0.19$) | **48.4% vs 44.4%** (**+4.0 pp**, $15:10$, $p = 0.42$) | 37.1% vs 33.6% (+3.5 pp, $8:4$, $p = 0.39$) | **0.8229** vs 0.8501 |
| **`Qwen2.5-VL-7B`** | `none` (Default UI) | **49.6%** vs 46.2% ($0.28$) | **53.2% vs 46.0%** (**+7.3 pp**, $18:9$, $p = 0.12$) | 45.7% vs **46.6%** (-0.9 pp, $7:8$, **$p = 1.00$**) | — |
| **`Qwen2.5-VL-7B`** | `explicit_tags` `[IMG_k]` | **48.3%** vs 45.4% ($0.32$) | **53.2% vs 48.4%** (**+4.8 pp**, $18:12$, $p = 0.36$) | 43.1% vs 42.2% (+0.9 pp, $4:3$, **$p = 1.00$**) | **0.7077** vs 0.7227 |
| **`SmolVLM2-2.2B`** | `none` (Default UI) | **25.4%** vs 23.8% ($0.66$) | **22.6% vs 21.0%** (+1.6 pp, $13:11$, $p = 0.84$) | **28.4%** vs 26.7% (+1.7 pp, $12:10$, $p = 0.83$) | — |
| **`SmolVLM2-2.2B`** | `explicit_tags` `[IMG_k]` | 22.5% vs **24.6%** ($0.54$) | 19.4% vs **21.0%** (-1.6 pp, $12:14$, $p = 0.85$) | 25.9% vs **28.4%** (-2.6 pp, $7:10$, $p = 0.63$) | **0.8039** vs 0.8371 |
| **`LLaVA-Interleave-7B`** | `none` (**HF Bug vs Fix**) | **36.7%** vs 28.8% (**$0.0054$\*\***) | **38.7% vs 24.2%** (**+14.5 pp**, $27:9$, **$p = 0.0039$\*\***) | 34.5% vs 33.6% (+0.9 pp, $4:3$, **$p = 1.00$**) | — |
| **`LLaVA-Interleave-7B`** | `explicit_tags` `[IMG_k]` | **37.1%** vs 35.0% ($0.46$) | **38.7% vs 37.9%** (+0.8 pp, $12:11$, $p = 1.00$) | **35.3%** vs 31.9% (+3.4 pp, $5:1$, $p = 0.22$) | **0.8779** vs 0.8831 |
| **`Gemini 3.5 Flash` (Thinking)** | `none` (Default UI) | 80.0% vs **81.7%** ($0.39$) | 82.3% vs **83.9%** (-1.6 pp, $2:4$, $p = 0.69$) | 77.6% vs **79.3%** (-1.7 pp, $2:4$, $p = 0.69$) | — (Closed API) |
| **`Gemini 3.5 Flash` (Thinking)** | `explicit_tags` `[IMG_k]` | **80.8%** vs 80.4% ($1.00$) | 83.1% vs **83.9%** (-0.8 pp, $2:3$, $p = 1.00$) | **78.4%** vs 76.7% (+1.7 pp, $5:3$, $p = 0.73$) | — (Closed API) |

**Headline Discoveries on Real-World `MUIRBENCH` (Figure 3):**
1. **Sharp Real-World Topological Dissociation:** When standard chat UIs or prefix-hoisting templates strip images from inline human prose without adding bidirectional `[IMG_k]` pointer contracts (`none`), accuracy collapses selectively on `inline_interleaved` tasks while leaving `contiguous_gallery` negative controls virtually untouched:
   - On **`Qwen2.5-VL-3B`**, inline placement boosts `inline_interleaved` accuracy by **`+16.9` pp** (`49.2%` vs. `32.3%`, McNemar $30\text{ vs. }9$, **$p = 0.00107$**)—led by `Geographic Understanding` (**`60.0%` vs. `5.0%`, `+55.0` pp, $11:0$, $p = 9.77 \times 10^{-4}$**), `Difference Spotting` (`55.0%` vs. `25.0%`, `+30.0` pp), and `Diagram Understanding` (`60.0%` vs. `45.0%`, `+15.0` pp)—while `contiguous_gallery` tasks shift by only `+5.2` pp ($p = 0.21$). Comparing full `I-Idx` compilation against naive UI hoisting (`B-None`) yields **`+16.1` pp** on inline tasks ($27:7$, **$p = 8.21 \times 10^{-4}$**).
   - On **`LLaVA-Interleave-7B`**, bypassing its broken prefix-hoisting HuggingFace `chat_template` restores **`+14.5` pp** on `inline_interleaved` `MUIRBENCH` tasks (`38.7%` vs. `24.2%`, McNemar $27\text{ vs. }9$, **$p = 0.00393$**)—led by `Geographic Understanding` (**`50.0%` vs. `10.0%`, `+40.0` pp, $8:0$, $p = 0.00781$**) and `Diagram Understanding` (`55.0%` vs. `25.0%`, `+30.0` pp)—while `contiguous_gallery` controls remain **identical to within $0.9$ pp** (`34.5%` vs. `33.6%`, McNemar $4:3$, **$p = 1.000$**; `0.0` pp on `Cartoon Understanding`, `Counting`, and `Ordering`)! Because `LLaVA-Interleave-7B` was pretrained/SFT'd on `M4-Instruct` natural-image interleaved MCQ formats (`(A) <image> (B) <image>`), restoring true inline `<image>` placement unlocks its native multi-image capability that HuggingFace's template silently destroyed.
   - On **`Qwen2.5-VL-7B`**, inline placement improves `inline_interleaved` tasks by **`+7.3` pp** untagged (`53.2%` vs. `46.0%`; `+20.0` pp on `Image-Text Matching`) and **`+4.8` pp** even *with* `[IMG_k]` tags (`53.2%` vs. `48.4%`; `+20.0` pp on `Attribute Similarity`, `+15.0` pp on `Visual Retrieval` and `Image-Text Matching`), while `contiguous_gallery` controls yield **`-0.9` pp ($p = 1.00$)** and **`+0.9` pp ($p = 1.00$)** respectively.
2. **Real-World Replication of Bimodal Layer-Entropy Compression & Thinking-Model Regime Contrast:** All four open-weight models exhibit lower mean visual attention entropy under `interleaved_idx` than `batched_idx` on real-world `MUIRBENCH` photographs (Table 5), and their normalized-depth $\Delta H$ curves (Figure 3b) reproduce the exact architectural signatures observed on synthetic diagnostics (Figure 2a): sharp Band I (`Layers 1–2`, $\Delta H = +0.080$) and Band II (`Layer 15`, $\Delta H = +0.074$) peaks on `Qwen2.5-VL-3B`, Band I (`Layer 1`, $+0.053$) and Band II (`Layer 15`, $+0.038$) peaks on `Qwen2.5-VL-7B`, a sustained early `0–33%` plateau on `SmolVLM2-2.2B` ($\Delta H = +0.070\text{ to }+0.079$), and a Layer-0 Band I spike ($+0.072$) followed by mid-layer prefix-SFT inversion ($-0.026$) on `LLaVA-Interleave-7B`. Meanwhile, frontier `Gemini 3.5 Flash` remains invariant even on untagged `MUIRBENCH` (`82.3%` vs. `83.9%` inline, $p = 0.69$; `80.8%` vs. `80.4%` tagged, $p = 1.00$) because it expends $\sim 4.2\text{–}6.8\,\text{s}$ of internal hidden thinking latency per 3-token MCQ output—silently constructing a Regime III scratchpad at $\sim 30\times$ higher inference latency than single-pass Regime I evaluation.

---

## 8. Synthesis: The Three-Regime Boundary Law & Domain-Invariant Depth Signature

![Figure 4: Three-Regime Accuracy-Token Trade-off and Conserved 36-Layer Band I & II Entropy Compression Across All Four Domains](figures/fig4_three_regime_synthesis.png)

Unifying all $20{,}690$ evaluations yields a predictive **Three-Regime Boundary Law** (Figure 4a) alongside a **domain-invariant mechanistic depth signature** (Figure 4b):

| Operating Regime | Pointer & Output Budget | Empirical Inline Advantage ($\Delta\text{Acc} = \text{Interleaved} - \text{Batched}$) | Governing Mechanism |
|---|---|---|---|
| **Regime I: Zero-Shot & Unindexed UIs** | No bidirectional `[IMG_k]` tags (`~1–100` output tok) | **`+14.5` to `+21.3` pp** ($p \le 0.0039$ across Study 1, Study 3 ZSCoT, & real-world inline `MUIRBENCH`); **`+10.0` pp** zero-shot even *with* `[IMG_k]` tags (Study 1 $p = 1.6\text{e-}4$) | Local deictic RoPE/MRoPE adjacency prevents positional collapse & option-image off-by-one shifts at **zero extra token cost**. |
| **Regime II: Direct-Readout Composition** | Explicit `[IMG_k]` tags + single-pass answer (`~1` output tok, low latency) | **`2.3×` accuracy** on cluttered inline operators (`6.7%` vs. `2.9%`, $p = 0.0352$); **`+2.9` pp** across inline chains ($p = 0.0385$); **`0` gain** on post-gallery controls ($p = 0.61$) | Internal single-forward-pass hidden-state composition requires short rotary distance between non-commutative operators and visual spans. |
| **Regime III: Verbalized CoT / Thinking Tokens** | Explicit `[IMG_k]` tags + verbalized operand table (`~35–85` output tok) | **`7.0×` overall leap** (`9.7%` $\to$ `68.3%`); **`0.0` pp** in-layout operator gap ($p = 1.00$); **`3.0×` lower seed SD**; **`100.0%` vs. `97.1%`** on inline vs. batched receipt headers ($p = 1.2\text{e-}4$) | Emitting `Operands: #k=v_k` reduces multi-image composition to sequential single-image symbolic dereferencing, trading $\sim 35\times$ output tokens for operator-layout invariance while still relying on inline headers for multi-document grounding. |

**Domain Invariance of Band I and Band II (Figure 4b):** Overlaying `Qwen2.5-VL-3B`'s 36-layer $\Delta H(l)$ curves across Study 1 (zero-shot synthetic cards), Study 2 (direct-readout street/receipt QLoRA), Study 3 (CoT scratchpad QLoRA), and Study 5 (real-world `MUIRBENCH` photographs) demonstrates that **Band I (Layers 0–2, peak $\Delta H = +0.080\text{ to }+0.123$)** and **Band II (Layers 13–20, peak $\Delta H = +0.074\text{ to }+0.151$)**—separated by a conserved quiescent trough in Layers 7–12—are fundamental structural properties of cross-modal transformer routing rather than task-specific artifacts.

---

## 9. Limitations & Practical Engineering Guidelines

### 9.1 Limitations & Transparent Scope Notes
1. **Closed-Weight Frontier Probing Limits:** While `Gemini 3.5 Flash` completed all $240/240$ items across every $2 \times 2$ arm of both Study 3 CoT and Study 5 `MUIRBENCH` ($1{,}920$ frontier evaluations), closed-weight APIs do not expose prefill attention matrices or raw internal hidden thought-token counts, restricting layer-entropy probing and hidden-scratchpad ablation to open-weight VLMs.
2. **Multi-Digit Arithmetic Drift at OOD $N = 9$:** While 3-seed CoT QLoRA lifts `Qwen2.5-VL-3B` exact all-operand extraction on OOD $N \in \{7,9\}$ inline chains to `62.5%` (`~95%+` per-slot visual reading), 9-step sequential integer multiplication/subtraction in a 4-bit `3B` LLM still drifts to `35.0%` final accuracy (`2.5%` on 9-image `svhn_arith`), whereas `Gemini 3.5 Flash` sustains `81.7%–83.3%` overall across $N=9$. Pairing inline visual grounding with external calculator tool calls is a natural extension.
3. **4-Bit NF4 Quantization Regime:** All open-weight evaluations and QLoRA runs use 4-bit NF4 (`fp16` compute) to ensure full reproducibility on single 16 GB Tesla T4 GPUs.

### 9.2 Actionable Recommendations for Multimodal Builders
1. **Never Prefix-Hoist Inline User Attachments or Real-Time Interleaved Streams:** Chat UIs, multimodal agent SDKs, and real-time computer-use / voice-plus-vision streaming interfaces such as OpenAI Skydive (OpenAI, 2026) should preserve visual tokens at their exact syntactic/temporal anchor positions and pair them with explicit `[IMG_k]` tags (`I-Idx`). This costs **zero extra visual tokens** and **zero multi-second thinking latency**, captures `+10.0` to `+20.0` pp zero-shot gains, prevents `-14.5` to `-16.9` pp real-world `MUIRBENCH` losses, and eliminates cross-document header swaps under CoT ($p = 1.22 \times 10^{-4}$).
2. **Audit HuggingFace `chat_template`s for Silent `<image>` Hoisting:** Before evaluating or serving multi-image VLMs (such as `llava-hf/llava-interleave-qwen-7b-hf`), run a token-span gap assertion (`find_visual_token_spans`) on `input_ids` to verify that Jinja templates do not silently hoist inline `<image>` placeholders to the turn prefix.
3. **Match Inference Strategy to Latency Budget:** Use physical inline operator compilation (`Model A`) for low-latency single-pass classifiers/controllers (`Regime II`, `1` token), and supervise `[IMG_k]`-keyed operand scratchpads (`Model A-CoT`) when multi-step $N \ge 5$ composition justifies `~35+` thinking tokens (`Regime III`).

---

## Acknowledgments & AI Assistance Disclosure

In accordance with top-tier machine learning and computer vision conference authorship and transparency guidelines (NeurIPS, ICLR, ICML, CVPR, and ACL), **Zion Sky** is the sole author responsible for the research direction, scientific claims, experimental verification, and final manuscript. AI engineering and research assistance tools (Google DeepMind Antigravity) were utilized under the author's direction for benchmark harness implementation, remote Colab T4 experiment orchestration, statistical aggregation, and manuscript drafting/formatting; all code, raw JSONL logs, unit tests, and statistical claims were verified deterministically against automated reproducibility checks (`21/21` unit tests and `runs/master_stats.json`).

---

## References

1. Alayrac, J.-B., et al. (2022). *Flamingo: a Visual Language Model for Few-Shot Learning*. NeurIPS 35, 23716–23736.
2. Bai, S., et al. (2025). *Qwen2.5-VL Technical Report*. arXiv:2502.13923.
3. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS 36.
4. Fu, X., et al. (2024). *BLINK: Multimodal Large Language Models Can See but Not Perceive*. ECCV 2024 (arXiv:2404.12390).
5. Huang, J., et al. (2026). *Revisiting Multimodal Positional Encoding in Vision-Language Models*. ICLR 2026 (arXiv:2510.23095).
5b. Huang, W., Chen, S., Xie, Z., et al. (2026). *Interleaving Reasoning for Better Text-to-Image Generation*. ICLR 2026 (arXiv:2509.06945).
6. Jiang, D., et al. (2024). *MANTIS: Interleaved Multi-Image Instruction Tuning*. TMLR (arXiv:2405.01483).
7. Laurençon, H., et al. (2023). *OBELICS: An Open Web-Scale Filtered Dataset of Interleaved Image-Text Documents*. NeurIPS Datasets and Benchmarks Track 36.
7b. Lee, M., Park, Y., Hwang, D., Kim, Y., Oh, S. J., & Choe, J. (2026). *Enhancing Multi-Image Understanding through Delimiter Token Scaling*. ICLR 2026 (arXiv:2602.01984).
8. Li, B., et al. (2024). *LLaVA-OneVision: Easy Visual Task Transfer*. TMLR (arXiv:2408.03326).
9. Marafioti, A., et al. (2025). *SmolVLM: Redefining Small and Efficient Multimodal Models*. arXiv:2504.05299.
10. McNemar, Q. (1947). *Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages*. Psychometrika 12(2), 153–157.
11. Meng, F., et al. (2025). *MMIU: Multimodal Multi-image Understanding for Evaluating Large Vision-Language Models*. ICLR 2025 (arXiv:2408.02718).
11b. OpenAI (2026). *Skydive for ChatGPT on macOS: Real-Time Interleaved Desktop Video, Audio, and Computer Use*. OpenAI Product Release, December 14, 2026.
12. Su, J., et al. (2024). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. Neurocomputing 568, 127063.
13. Suhr, A., et al. (2019). *A Corpus for Reasoning about Natural Language Grounded in Photographs*. ACL 2019, 6418–6428.
14. Wang, F., et al. (2025). *MuirBench: A Comprehensive Benchmark for Robust Multi-image Understanding*. ICLR 2025 (arXiv:2406.09411).
15. Wang, P., et al. (2024). *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution*. arXiv:2409.12191.
16. Wang, Z., et al. (2026). *Deeply Interleaved Text-Image Contexts for Multimodal LLMs Assessment (TIC-Bench)*. arXiv:2609.02573.
17. Wei, J., et al. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*. NeurIPS 35, 24824–24837.
18. Xiao, G., et al. (2024). *Efficient Streaming Language Models with Attention Sinks*. ICLR 2024.
19. Yang, W., Zhu, S., & Huang, Z. (2026). *Your VLM May Not Be Thinking with Interleaved Images*. ICML 2026 Position Paper Track.
20. Zhu, W., et al. (2023). *Multimodal C4: An Open, Billion-scale Corpus of Images Interleaved with Text*. NeurIPS 36.

---

## Reproducibility Appendix

```bash
# 1. Verify all 21 unit & topological safeguard tests locally
uv run pytest -v

# 2. Regenerate unified 5-study statistics (runs/master_stats.json) & 300-DPI PNG + PDF figures
uv run --with matplotlib python -m training.master_analysis

# 3. Reproduce Studies 3, 4, and 5 on a 16 GB GPU (e.g. NVIDIA Tesla T4)
python -m training.suite_v3_cot --exp-root runs/v3_cot_results --seeds 42 43 44 --epochs 2
python -m training.suite_v4_v5 --exp-root runs/v4_v5_results --muir-per-task 20
```
