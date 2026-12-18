# When Does Image Interleaving Help? A Controlled Study of Layout, Indexing, and Reasoning in Vision–Language Models

**Author:** Zion Sky (`inline-vlm-lab`)  
**Repository & Reproducibility Suite:** `https://github.com/zionsky0/inline-vlm-lab` (`core/`, `training/`, `benchmarks/`, `apps/`, `paper/`)  
**Independent Problem Counts & Empirical Scale:** **$K = 190$** independent synthetic multi-image problems (Studies 1 & 4 + Mechanistic Interventions), **$K = 120$** unique multi-step base problems ($n = 240$ counterbalanced twins; Studies 2 & 3 + Oracle Text-Only controls), **$K = 120$** counterbalanced natural-image pairs ($n = 240$ across 12 `MuirBench` tasks; Study 5 + Within-Model Reasoning-Budget study), and **$K = 360$** high-power natural-image pairs ($n = 720$, $60$/task; Expanded `MuirBench` Study 5b)—totaling **$37{,}320$ clean model-sample evaluations** across **$140$ runs**, **$15$ matched QLoRA adapters**, and **$5$ multimodal models** (`Qwen2.5-VL-3B`, `Qwen2.5-VL-7B`, `SmolVLM2-2.2B`, `LLaVA-Interleave-7B`, and `Gemini 3.5 Flash`).

---

## Abstract

Multimodal chat interfaces, SDK wrappers, and production HuggingFace `chat_template`s routinely hoist user-placed inline images into a contiguous prefix gallery (`[IMG_1]...[IMG_k] <text>`), separating visual spans from the clauses and operators that reference them. Yet prior work leaves unclear *when* preserving inline image positions improves vision–language model (VLM) accuracy beyond explicit symbolic indexing (`[IMG_k]`), *why* prefix hoisting degrades zero-shot binding, and *how* layout sensitivity interacts with Chain-of-Thought (CoT) reasoning and model scale. We introduce **`inline-vlm-lab`**, an intermediate-representation prompt compiler, MRoPE position-ID intervention suite, and sliced eager-attention probe that independently vary **sequence layout** (`interleaved`, `batched_prefix`, `batched_suffix`), **symbolic indexing** (`[IMG_k]` vs. `none`), and **reasoning budget** (`direct` vs. `CoT`) under pinned visual-token parity and validated strict answer parsers. Across six experimental suites spanning `37,320` evaluations and five VLMs, cluster-level permutation, Holm–Bonferroni multiplicity, and Schuirmann TOST equivalence analyses establish three core findings:

1. **When Interleaving Helps (Indexing, Topology, and Scale):** Without `[IMG_k]` tags, inline placement yields large accuracy gains across synthetic diagnostics (`+20.5` pp), zero-shot CoT (`+22.5` pp), and real-world inline `MuirBench` tasks (`+15.9` pp on `Qwen2.5-VL-3B`; `+14.5` pp after fixing a silent prefix-hoisting bug in `LLaVA-Interleave-7B`'s official template). Scaling `MuirBench` to $n = 720$ demonstrates that **`Qwen2.5-VL-3B` retains a multiplicity-robust `+7.0` pp inline-task advantage even with explicit `[IMG_k]` tags**, whereas `Qwen2.5-VL-7B` closes the tagged gap (`-0.3` pp).
2. **Rotary Distance vs. Causal Instruction Flow:** Holding token IDs and causal masking fixed, pure MRoPE boundary position-ID gaps degrade `Qwen2.5-VL-3B` accuracy by `-22.1` pp (`48.4% -> 26.3%`) and suppress late-layer attention on the queried target image, while `batched_suffix` (`Text -> Gallery`) recovers `+6.8` pp over `batched_prefix`, confirming contributions from both rotary proximity and leftward causal instruction availability.
3. **Token Budgets, Scratchpads, and Scale:** Under exact BPE tokenization, supervised CoT scratchpads (`33.3×` output tokens) lift `Qwen2.5-VL-3B` from `7.6%` to `66.0%` with formal `±3.0` pp layout equivalence on inline operators, whereas zero-shot CoT on identical T4 hardware bridges untagged prefix hoisting at `7B` (`2.5×–3.8×` latency) but leaves an `+18.6` pp gap at `3B`.

---

## 1. Introduction

Human multimodal prompts frequently embed images directly inside syntactic clauses—*"identify the satellite map matching `<map A>`: `(A) <map 1>` `(B) <map 2>`"*, *"compute `<plate 1>` minus `<plate 2>` times `<plate 3>`"*—or interleave live video frames with spoken audio and actions in real-time computer-use systems such as OpenAI Skydive (OpenAI, 2026 [19]). In contrast, most multimodal chat frontends, API wrappers, and several HuggingFace `chat_template` serializers strip images out of their inline positions and hoist them into a prefix gallery (`<vis_1>...<vis_N> \n <text>`).

While interleaved image–text corpora are well established in VLM pretraining and instruction tuning (Alayrac et al., 2022 [1]; Laurençon et al., 2023 [10]; Zhu et al., 2023 [29]; Jiang et al., 2024 [9]; F. Li et al., 2024 [13]), four empirical and mechanistic questions remain open when model weights and per-image visual token budgets are held fixed at inference or adaptation time:

1. **Beyond Referential Ambiguity:** Once explicit `[IMG_k]` pointer tags disambiguate image references in both layouts, when does preserving physical inline image placement still improve accuracy—particularly on real-world natural-image tasks?
2. **Rotary Distance vs. Causal Information Flow:** Because hoisting images to a turn prefix simultaneously increases text–image positional distance *and* places images before task instructions under causal masking, how much of the prefix-hoisting penalty arises from pure rotary positional distance versus leftward causal instruction starvation?
3. **Target-Image Grounding vs. Attention Dispersion:** Does inline placement merely sharpen renormalized image-span entropy—which could reflect recency bias or vanishing total visual attention—or does it increase unnormalized visual attention mass and selective grounding on the *queried target image*?
4. **Interaction with Reasoning Budgets and Scale:** How do exact BPE output-token budgets, intermediate CoT supervision, lossless oracle text operands, and within-model inference-time reasoning interact with layout sensitivity across model scales?

We investigate these questions using **`inline-vlm-lab`** across six controlled and natural-image experimental suites. To keep effective sample sizes transparent alongside total model-sample evaluations ($37{,}320$ across $140$ runs and $15$ QLoRA adapters), we foreground the number of **independent problems or counterbalanced clusters ($K$)** in every study:
- **Study 1 & Study 4 (`K = n = 190` independent synthetic problems/arm, $N_{\text{img}} \in \{2,4,6,8,10\}$):** 4-task diagnostic curriculum evaluated zero-shot across four open-weight VLMs (`Qwen2.5-VL-3B`, `Qwen2.5-VL-7B`, `SmolVLM2-2.2B`, `LLaVA-Interleave-7B`) and under QLoRA on `Qwen2.5-VL-3B` ($4{,}370$ core evaluations).
- **Mechanistic Causal & Grounding Suite (`K = n = 190` independent problems/arm; `n = 70` matched $N \in \{2,4\}$ subset on `LLaVA-7B`):** 8-arm `Qwen2.5-VL-3B` causal-flow (`batched_suffix`) and MRoPE boundary position-ID gap ($\Delta_{\text{pos}} \in \{+256, +1024\}$) interventions plus target-image grounding probes across `Qwen2.5-VL-3B`, `SmolVLM2-2.2B`, and `LLaVA-Interleave-7B` ($2{,}230$ evaluations).
- **Study 2, Study 3, & Oracle-Operand Controls (`K = 120` unique base problems, $n = 240$ counterbalanced `orig`/`perm` items/arm, $N_{\text{img}} \in \{3,5,7,9\}$):** 1:1 bit-for-bit paired zero-scratchpad Direct Readout vs. structured CoT Scratchpad evaluation across 3-seed QLoRA (`12` adapters), zero-shot open-weight baselines, `Gemini 3.5 Flash`, and lossless **Oracle-Operand Text-Only** arithmetic controls ($13{,}440$ evaluations).
- **Study 5, Within-Model Reasoning-Budget Study, & High-Power `MuirBench` Expansion (`K = 120` pairs [$n=240$] and `K = 360` pairs [$n=720$], 12 tasks):** Stratified human-authored natural-image evaluation across all five models ($n=240$), within-model Direct vs. CoT reasoning-budget sweeps on `Qwen2.5-VL-3B/7B` ($n=240$, identical T4 hardware), and a $3\times$ expanded balanced 12-task `MuirBench` evaluation ($n=720$, $60$/task) across `Qwen2.5-VL-3B`, `Qwen2.5-VL-7B`, and `SmolVLM2-2.2B` ($17{,}280$ evaluations).

---

## 2. Related Work

### 2.1 Interleaved Pretraining, Instruction Tuning, and Serialization Bugs
Flamingo (Alayrac et al., 2022 [1]) introduced gated cross-attention over interleaved web text and images, motivating open corpora such as OBELICS (Laurençon et al., 2023 [10]) and MMC4 (Zhu et al., 2023 [29]). Multi-image instruction-tuning suites including MANTIS (Jiang et al., 2024 [9]), LLaVA-NeXT-Interleave (F. Li et al., 2024 [13]), and LLaVA-OneVision (B. Li et al., 2024 [12]) demonstrated transfer across multi-image and video benchmarks. Rather than varying training corpora, we hold model weights (or matched QLoRA capacity) and per-image token counts fixed to isolate prompt serialization—uncovering a production bug in `llava-hf/llava-interleave-qwen-7b-hf`'s bundled HuggingFace Jinja `chat_template`, which silently hoists all `<image>` placeholders to the turn prefix and costs $14.5$ pp on inline `MuirBench` tasks ($p_{\text{clust}} = 0.0025, p_{\text{Holm}} = 0.020$).

### 2.2 Multi-Image Benchmarks
Recent multi-image benchmarks—BLINK (Fu et al., 2024 [4]), `MuirBench` (F. Wang et al., 2025 [22]), MMIU (Meng et al., 2025 [16]), and TIC-Bench (Z. Wang et al., 2026 [24])—evaluate $2\text{–}10+$ images across geographic, diagram, retrieval, counting, and ordering tasks, improving over 2-image verification (NLVR2; Suhr et al., 2019 [21]). Because fixed benchmark prompts confound human prompt structure with prefix hoisting and `[IMG_k]` tagging, we compile `MuirBench` ($n=240$ and $n=720$) through a $2 \times 2$ (`layout` $\times$ `indexing`) factorial and test direct layout-by-topology interactions ($\Delta_{\text{inline}} - \Delta_{\text{gallery}}$) both overall and stratified within mixed-topology tasks.

### 2.3 Positional Encodings, Causal Masking, and Cross-Modal Attention
Rotary Position Embeddings (RoPE; Su et al., 2024 [20]) encode relative token offsets via phase rotations, inducing distance decay and attention sinks (Xiao et al., 2024 [26]). Open-weight VLMs differ in vision encoders (SigLIP; Zhai et al., 2023 [28]), visual token compression, and rotary geometry: `SmolVLM2-2.2B` ($81$ tok/img pixel-shuffle; Marafioti et al., 2025 [14]) and `LLaVA-Interleave-7B` ($729$ tok/img patch MLP) use **1D RoPE**, whereas `Qwen2-VL` and `Qwen2.5-VL` ($256$ tok/img; P. Wang et al., 2024 [23]; Bai et al., 2025 [2]) use **3D Multimodal RoPE (MRoPE)**. Concurrent work alters pretraining frequency allocation (MRoPE-I; J. Huang et al., 2026 [7]) or scales inter-image delimiter tokens (Lee et al., 2026 [11]). Because cross-model comparisons alone cannot separate positional encoding from backbone and training differences, we treat cross-architecture depth curves descriptively and introduce **within-model MRoPE boundary position-ID interventions (`PosGap`)** alongside **`batched_suffix` causal-flow controls** to isolate rotary distance from causal masking.

### 2.4 Chain-of-Thought Scratchpads and Multimodal Reasoning
Chain-of-Thought prompting (Wei et al., 2022 [25]) externalizes intermediate states into generated text tokens. Recent work studies *output-side* image–text interleaving (IRG; W. Huang et al., 2026 [8]) or questions whether VLMs rely on generated visual thoughts (Yang et al., 2026 [27]). Complementary to output-side synthesis, we study *input-side* layout interaction with verbalized reasoning—combining exact BPE token accounting, conditional accuracy given exact operand extraction, lossless oracle text-only controls, and within-model reasoning-budget sweeps.

---

## 3. Experimental Design, Controls, and Statistical Methodology

### 3.1 Canonical IR and Prompt Serialization Arms (`core/compiler.py`)
Every prompt is authored once as a layout-agnostic `Conversation` of ordered `TextPart` and `AssetPart` nodes (`core/ir.py`) and compiled deterministically into five controlled serializations (Table 1):

### Table 1: Prompt Compilation and Mechanistic Intervention Arms

| Arm | Layout & Indexing | Compiled Sequence Order & Mechanistic Role |
|---|---|---|
| **`I-Idx` (`Model A`)** | `interleaved` + `explicit_tags` | `... text_1 [IMG_1] <vis_1> text_2 [IMG_2] <vis_2> ...` (Inline co-location + `[IMG_k]` tags) |
| **`B-Pre-Idx` (`B-Idx`, `Model B`)** | `batched_prefix` + `explicit_tags` | `[IMG_1] <vis_1> [IMG_2] <vis_2> ... text_1 [IMG_1] text_2 [IMG_2] ...` (Prefix gallery; images precede instructions) |
| **`B-Suf-Idx` (Causal Control)** | `batched_suffix` + `explicit_tags` | `... text_1 [IMG_1] text_2 [IMG_2] \n [IMG_1] <vis_1> [IMG_2] <vis_2>` (Contiguous gallery *after* full instructions & question) |
| **`I-Idx + PosGap(Δ)`** | `interleaved` + MRoPE $+\Delta_{\text{pos}}$ | **100% identical `input_ids` and causal mask to `I-Idx`**; injects $+\Delta_{\text{pos}} \in \{256, 1024\}$ rotary gap at each text$\leftrightarrow$image boundary |
| **`I-None` / `B-Pre-None` / `B-Suf-None`** | `none` (untagged) | Untagged inline `<vis_k>` vs. untagged prefix/suffix gallery + generic inline `[image]` fallback text |

### 3.2 Implementation Safeguards, Parser Validation, and Attention Probe Complexity
All code and statistical routines are verified by **`24/24` automated unit tests** (`tests/test_core.py`, `tests/test_training.py`):
1. **Pinned Visual-Token & Precision Parity:** On `Qwen2.5-VL` (`3B`/`7B`), `min_pixels = max_pixels = 200,704` fixes every image to exactly $256$ visual tokens across all arms and $N_{\text{img}}$. Uniform 4-bit NF4 double-quantization (`fp16` compute; Dettmers et al., 2023 [3]) was deliberately enforced across all open-weight models (`2.2B`–`7B`) so zero-shot inference, QLoRA fine-tuning, and full-sequence eager-attention probes execute on identical 16 GB NVIDIA Tesla T4 GPUs without cross-device or mixed-precision confounds. Frontier runs query `gemini-3.5-flash` (Google DeepMind, 2026 [5]) at `temperature = 0.0`.
2. **Validated Strict Answer Parsers & Historical Rescoring Audit:** To prevent sign false-positives (`-42` matching `42`), decimal substring matches (`2.5` matching `2`), echoed prompt-index matches (`"between Grid 1 and Grid 2"` matching `2`), negated mentions (`not 42`), or truncated CoT traces ending in intermediate numbers, `classify_prediction` (`core/providers/hf_probe.py`) uses validated standalone/marker-anchored numeric extraction (`extract_direct_number`) for direct outputs and requires an explicit terminal answer marker (`Answer:`, `Final Answer =`, `The answer is`, or integer `\boxed{}`) without bare last-integer fallback for CoT (`extract_cot_final_integer(..., allow_fallback=False)`). Rescoring all `20,690` historical evaluations changed **`181 / 20,690` (`0.875%`)** exact-match flags (`4` in Study 1, `60` `-1` vs. `1` sign flips in Study 2, `77` truncated zero-shot traces in Study 3, `40` in Studies 4–5, and `0 / 1,920` on `Gemini 3.5 Flash`); **all statistics, tables, and figures in this paper report the strict validated scores**.
3. **Exact Tokenizer BPE Accounting:** For every open-weight run, output lengths are measured directly with each model's official HuggingFace BPE tokenizer (`tokenizers.Tokenizer.from_pretrained`), while `Gemini 3.5 Flash` uses exact API-reported `candidates_tokens`, explicitly distinguishing hard `max_new_tokens` caps, bare zero-scratchpad answers (which average `2.59` BPE tokens in `Qwen2.5-VL` because digits and signs tokenize individually), and multi-step CoT traces (`86.37` BPE tokens).
4. **Sliced Eager-Attention Probe & Complexity Accounting:** Standard decoding uses batched `sdpa`. When probing attention, a single bounded-length `eager` prefill pass (`logits_to_keep=1`) attaches forward hooks across all $L$ decoder layers. Note that **underlying eager self-attention computation remains $\mathcal{O}(N_h S^2)$ in sequence length $S$ per layer**, with a transient single-layer peak tensor of size $N_h \times S \times S$ that is immediately released (`return (attn_out, None)`) before layer $l+1$ executes. What our hook bounds to **$\mathcal{O}(|Q_{\text{target}}| \cdot L \cdot N_{\text{img}})$ is retained cross-layer summary storage** (reducing `[N_h, |Q_target|, S]` over the $N_{\text{img}}$ visual spans $[s_k, e_k)$ on-GPU before CPU transfer), avoiding $\mathcal{O}(L \cdot N_h S^2)$ multi-layer VRAM accumulation. For each layer $l$, we record:
   - **Total unnormalized visual attention mass:** $M_{\text{vis}}^{(l)} = \frac{1}{|Q_{\text{target}}| N_h} \sum_{q,h} \sum_{k=1}^{N_{\text{img}}} m_k^{(l,h,q)}$, where $m_k^{(l,h,q)} = \sum_{t \in [s_k, e_k)} A_{q,t}^{(l,h)}$;
   - **Queried target-image attention share (on single-target items with ground-truth slot $k^*$):** $p_{k^*}^{(l)} = \frac{1}{|\mathcal{A}^{(l)}|} \sum_{(h,q) \in \mathcal{A}^{(l)}} m_{k^*}^{(l,h,q)} / \sum_{m=1}^{N_{\text{img}}} m_m^{(l,h,q)}$ over active head-query pairs $\mathcal{A}^{(l)}$ ($\sum_m m_m > 10^{-12}$);
   - **Last-image recency share $p_{N_{\text{img}}}^{(l)}$** and **normalized cross-image Shannon entropy:**
     $$p_{k}^{(l,h,q)} = \frac{m_k^{(l,h,q)}}{\sum_{m=1}^{N_{\text{img}}} m_m^{(l,h,q)}}, \qquad H_{\text{norm}}^{(l)} = \frac{1}{|Q_{\text{target}}|\,N_h} \sum_{q \in Q_{\text{target}}} \sum_{h=1}^{N_h} \left(-\frac{1}{\ln N_{\text{img}}} \sum_{k:\, p_{k}^{(l,h,q)} > 10^{-12}} p_{k}^{(l,h,q)} \ln p_{k}^{(l,h,q)}\right) \in [0, 1]. \quad (1)$$

### 3.3 Statistical Inference: Clustering, Equivalence (TOST), Interactions, and Multiplicity
- **Cluster-Level Inference:** For independent items ($K=190$ in Studies 1 & 4), we report exact two-sided McNemar $p$-values (McNemar, 1947 [15]). For clustered trials ($K=120$ base items with `orig`/`perm` twins $\times 3$ seeds in Studies 2–3; $K=120$ or $K=360$ counterpart pairs in `MuirBench`), we report two-sided cluster-level Rademacher sign-flip permutation $p$-values ($p_{\text{clust}}$; exact over $2^{K_{\neq 0}}$ for $K_{\neq 0} \le 18$, $10{,}000$ permutations otherwise) and $2{,}000$-resample cluster-bootstrap 95% CIs.
- **Equivalence Testing (TOST):** Because non-significance ($p > 0.05$) does not establish invariance, we test practical equivalence via cluster-level Schuirmann Two One-Sided Tests (Schuirmann, 1987 [18]) and 90% cluster-bootstrap CIs at explicit margins $\epsilon \in \{\pm 3.0\text{ pp}, \pm 5.0\text{ pp}\}$.
- **Direct Subgroup Interactions:** To test whether layout effects differ between inline and gallery prompt structures, we test $H_0: \Delta_{\text{inline}} - \Delta_{\text{gallery}} = 0$ via two-sample cluster-label permutation ($p_{\text{interaction}}$) plus task-stratified permutation within mixed-topology `MuirBench` tasks.
- **Multiplicity Control:** Across a pre-specified family of $13$ primary confirmatory layout comparisons spanning all studies, we report step-down Holm–Bonferroni adjusted $p$-values ($p_{\text{Holm}}$; Holm, 1979 [6]), labeling task-specific breakdowns exploratory.

---

## 4. Mechanistic Decomposition & Zero-Shot Binding (Study 1, Study 4, and Interventions)

### 4.1 Disentangling MRoPE Rotary Distance from Leftward Causal Flow (`K = 190`)
On `Qwen2.5-VL-3B-Instruct` across Study 1's four synthetic tasks (`attr_swap`, `key_value_lookup`, `arith_chain`, `visual_diff`, $N_{\text{img}} \in \{2,4,6,8,10\}$), standard zero-shot inline placement (`I-Idx`) outperforms prefix hoisting (`B-Pre-Idx`) by **`+10.5` pp** on the original `max_new_tokens=16` sweep (`47.9%` vs. `37.4%`, $23:3$, $p = 8.80 \times 10^{-5}$, **$p_{\text{Holm}} = 9.7 \times 10^{-4}$**) and **`+11.1` pp** on our matched 8-arm probed sweep (`48.4%` vs. `37.4%`, $26:5$, $p = 1.92 \times 10^{-4}$), and by **`+20.5` pp** without tags (`47.4%` vs. `26.8%`, $42:3$, $p = 8.65 \times 10^{-10}$, **$p_{\text{Holm}} < 10^{-6}$**).

To determine *why* prefix hoisting hurts even when `[IMG_k]` tags are present, we execute two orthogonal interventions on `Qwen2.5-VL-3B` ($K=190$; Figure 2, Table 2):
1. **Pure MRoPE Boundary Position-ID Gap (`PosGap`):** Wrapping `Qwen2_5_VLModel.get_rope_index` (`install_qwen_mrope_posgap`), we evaluate `I-Idx` with **100% identical `input_ids`, identical causal attention mask, identical single `[IMG_k]` labels, identical sequence length, and identical within-image 2D `(T,H,W)` spatial patch offsets**, adding only a synthetic rotary position jump $+\Delta_{\text{pos}} \in \{256, 1024\}$ (~1 or ~4 image-span widths) at each text$\leftrightarrow$image boundary (and shifting `rope_deltas` accordingly). Accuracy drops monotonically from **`48.4%` ($\Delta_{\text{pos}}=0$) to `36.3%` ($\Delta_{\text{pos}}=+256$, $-12.1$ pp, $24:1$, $p = 1.55 \times 10^{-6}$)**—matching `B-Pre-Idx` (`37.4%`)—and plunges to **`26.3%` at $\Delta_{\text{pos}}=+1024$ (`-22.1` pp, $45:3$, $p = 1.31 \times 10^{-10}$, $p_{\text{Holm}} < 10^{-6}$)**, while `key_value_lookup` falls from `87.5%` $\to$ `45.0%` $\to$ `30.0%` and attribute-swap errors jump $6.4\times$ (`5` $\to$ `18` $\to$ `32`).
2. **Causal Instruction Availability (`batched_suffix`, `Text -> Gallery`):** Moving the contiguous image gallery to the *end* of the user prompt (`B-Suf-Idx`)—so every visual token can causally attend leftward to the full task instructions and question while remaining grouped in a non-interleaved gallery—recovers **`+6.8` pp** over `B-Pre-Idx` (`44.2%` vs. `37.4%`, $19:6$, $p = 0.0146$; `key_value_lookup`: `72.5%` vs. `42.5%`), and **`+9.5` pp** without tags (`B-Suf-None` `35.8%` vs. `B-Pre-None` `26.3%`, $20:2$, $p = 1.21 \times 10^{-4}$). Yet `I-Idx` still exceeds `B-Suf-Idx` by $+4.2$ pp (`48.4%` vs. `44.2%`, 95% CI `[+0.5, +8.4]` pp, $p = 0.077$; untagged `I-None` vs. `B-Suf-None`: **`+11.6` pp**, $26:4$, $p = 5.95 \times 10^{-5}$).

![Figure 2: Queried Target-Image Attention Share Across Depth and Causal vs. Rotary Accuracy Decomposition on Study 1.](figures/fig2_cross_architecture_rope_and_entropy.png)

*Figure 2: **(a)** Mean attention share $p_{k^*}$ directed specifically to the **queried target image $k^*$** across normalized decoder depth on single-target items ($n=90$ across `attr_swap` and `key_value_lookup`), plotted against the exact uniform-chance baseline (`19.8%`). Deep routing layers (`0.70–0.95` depth) selectively amplify target-image grounding up to `37.1%` under `I-Idx`, whereas pure MRoPE boundary separation ($\Delta_{\text{pos}} = +1024$) flattens target selection (`-13.3` pp peak drop). **(b)** Study 1 ($K=190$) accuracy decomposition across MRoPE rotary distance (`PosGap`) and leftward causal instruction availability (`B-Suf-Idx` vs. `B-Pre-Idx`).*

### Table 2: Study 1 Mechanistic Decomposition & Cross-Architecture Target-Grounding Summary (`K = 190`, Strict Scoring)

| Condition / Model ($K$ Independent Items) | Acc (`Swaps`) | Paired Comparison ($\Delta$, Exact McNemar $p$) | Total Visual Mass | Mean Target Share $p_{k^*}$ ($n=90$) | Last-Image Share $p_N$ |
|---|---:|---|---:|---:|---:|
| `Qwen2.5-VL-3B` · **`I-Idx` ($\Delta_{\text{pos}}=0$)** ($K=190$) | **48.4%** (`5`) | Reference inline condition | **0.1366** | **23.8%** (peak **37.1%**) | 25.2% |
| `Qwen2.5-VL-3B` · **`I-Idx + PosGap(+256)`** ($K=190$) | 36.3% (`18`) | **-12.1 pp** vs `I-Idx` ($24:1$, **$p = 1.55 \times 10^{-6}$**) | 0.1235 | 22.8% | 24.1% |
| `Qwen2.5-VL-3B` · **`I-Idx + PosGap(+1024)`** ($K=190$) | 26.3% (`32`) | **-22.1 pp** vs `I-Idx` ($45:3$, **$p = 1.31 \times 10^{-10}$**) | 0.1139 | 21.0% (`-13.3` pp peak) | 23.6% |
| `Qwen2.5-VL-3B` · **`B-Suf-Idx` (`Text -> Imgs`)** ($K=190$) | 44.2% (`9`) | **+6.8 pp** vs `B-Pre-Idx` ($19:6$, **$p = 0.0146$**) | **0.1455** | 23.1% | 29.6% |
| `Qwen2.5-VL-3B` · **`B-Pre-Idx` (`Imgs -> Text`)** ($K=190$) | 37.4% (`2`) | **-11.1 pp** vs `I-Idx` ($26:5$, **$p = 1.92 \times 10^{-4}$**) | 0.0867 | 22.8% | 19.0% |
| `Qwen2.5-VL-7B` · `I-Idx` vs `B-Pre-Idx` ($K=190$) | **51.6%** vs 48.4% | `+3.2 pp` ($p = 0.21$; untagged `49.5%` vs `47.9%`) | **0.1201** vs 0.0647 | — | — |
| `SmolVLM2-2.2B` · `I-Idx` vs `B-Pre-Idx` ($K=190$) | **13.2%** vs 12.1% | `+1.1 pp` ($p = 0.84$; `B-Suf-Idx`: `12.1%`) | **0.0697** vs 0.0422 | 21.7% vs 21.6% | 36.2% vs 32.8% |
| `LLaVA-Interleave-7B` · Full $K=190$ / Probed $K=70$ ($N \in \{2,4\}$) | **10.5%** vs 9.5% / **11.4%** vs **11.4%** | `+1.1 pp` ($p = 0.79$) / **`0.0 pp` ($p = 1.00$)** | **0.1044** vs 0.0772 | **55.2%** vs 54.8% (chance 37.5%) | 54.0% vs 52.1% |

### 4.2 Target-Image Grounding, Visual Mass, and Resolving the `LLaVA` Parser Artifact
Table 2 addresses three critical validity questions regarding attention probing:
1. **No Low-Mass Renormalization Artifact:** Across all four open-weight models, inline placement (`I-Idx`) *increases* unnormalized total visual attention mass by **`51%–86%`** relative to `B-Pre-Idx` (`Qwen-3B`: `0.137` vs. `0.087`; `Qwen-7B`: `0.120` vs. `0.065`; `SmolVLM2`: `0.070` vs. `0.042`; `LLaVA-7B`: `0.104` vs. `0.077`).
2. **Queried Target-Image Grounding vs. Recency:** On `Qwen2.5-VL-3B`, `I-Idx` achieves higher mean target-image share (`23.8%` vs. `22.8%` `B-Pre-Idx` and `21.0%` `PosGap+1024`), peaking at **`37.1%` in deep layers** (vs. `19.8%` uniform chance), and per-instance target-share gains $\Delta p_{k^*,i}$ track behavioral wins (`+1.37` pp mean target-share gain on the `26` `Interleaved-Only` correct items vs. `+0.90` pp on ties and `-0.30` pp on the `5` `Batched-Only` items). By contrast, compact `SmolVLM2-2.2B` exhibits strong last-image recency bias (`36.2%` of visual attention on image $N_{\text{img}}$ vs. `21.7%` on target $k^*$), explaining why its large entropy drop ($\Delta H = +0.049$) yields only a `+1.1` pp overall accuracy shift.
3. **Why Cross-Architecture Depth Profiles Are Descriptive & Resolution of `LLaVA`'s Synthetic Anomaly:** Because the four models differ simultaneously in model family, training data, and visual token density (`81`, `256`, `729` tok/img), their layer-entropy profiles (bimodal `0–10%` and `35–60%` depth peaks in `Qwen2.5-VL-3B/7B` vs. an early `4–30%` plateau in `SmolVLM2-2.2B`) should be interpreted as **descriptive signatures of these specific models** rather than isolated effects of 1D vs. 3D RoPE. Crucially, our strict parser audit resolved why `LLaVA-Interleave-7B` previously appeared to drop by `-5.8` pp inline on Study 1: in `B-Pre-Idx`, `LLaVA` frequently output `"There are no cells that differ between Grid X and Grid Y"`, and legacy word-boundary regex matching falsely scored `14` wrong responses as correct whenever the expected difference equaled `X` or `Y`! Under strict rescoring, `LLaVA-Interleave-7B` shows **no synthetic degradation** (`10.5%` inline vs. `9.5%` batched across all $K=190$ items, $p = 0.79$; and **`11.4%` vs. `11.4%` on the exact $N \in \{2,4\}$ probed subset, $K=70$**).

---

## 5. Studies 2 & 3 + Oracle Controls: Exact Token Budgets and Symbolic Scratchpads

### 5.1 Study 2 Zero-Scratchpad Direct Readout & Oracle Text-Only Direct Control (`K = 120` Clusters)
In Study 1, 2-epoch QLoRA saturates single-attribute lookup (`attr_swap`, `key_value_lookup`) to `100%` across all arms (`all` $K=190$ strict: `58.9%` vs. `55.8%`, $p = 0.18$; compositional transfer `Model A→Batched` `21.0%` vs. `Model B→Interleaved` `14.0%`). Study 2 removes lookup ceilings using three multi-step tasks (`svhn_arith` [$K=40$], `visual_program` [$K=40$], and post-gallery negative control `receipt_audit` [$K=40$], $n=240$ counterbalanced `orig`/`perm` items/arm across $N_{\text{img}} \in \{3,5,7,9\}$) under a hard generation cap of `max_new_tokens = 16`.

Exact `Qwen2.5-VL` BPE tokenization confirms that **`100.0%` of Study 2 QLoRA outputs are bare integers with zero intermediate scratchpad tokens**, averaging **`2.59 ± 0.76` BPE tokens** (`median = 3.0`, `p95 = 4`, because digits and minus signs tokenize individually; `4.0%` are single-digit 1-BPE-token answers). Under strict sign-aware scoring (which removes `60 / 4,800` legacy `-1` vs. `1` false positives):
- Across `3` QLoRA seeds (`6` adapters; Table 3), inline training (`Model A`) shows a modest, **non-significant `+2.29` pp trend** on pooled inline operator chains (`10.62% ± 0.63%` vs. `8.33% ± 1.44%`, 95% cluster CI `[+0.00, +4.79]` pp, $p_{\text{McNemar}} = 0.080$, $p_{\text{clust}} = 0.119$, **$p_{\text{Holm}} = 0.357$**)—concentrated in exploratory `svhn_arith` (`6.67% ± 0.72%` vs. `2.50% ± 1.25%`, $+4.17$ pp, unadjusted $p_{\text{McNemar}} = 0.0129, p_{\text{clust}} = 0.0469$) while `visual_program` (`14.58%` vs. `14.17%`, $p_{\text{clust}} = 1.00$) and `receipt_audit` (`1.67%` vs. `3.33%`, $p_{\text{clust}} = 0.40$; subgroup interaction $+3.96$ pp, $p_{\text{interaction}} = 0.079$) show no reliable difference.
- **Oracle-Operand Text-Only Direct Control (`Exp C`):** Replacing every image in the `240` items with lossless ground-truth ASCII text (`[Plate center=14]`, `[Card: MUL 4]`, `[Receipt A12: SUB=42, ...]`, `0%` visual OCR error) still yields only **`2.92%` inline / `2.08%` prefix** on zero-shot `Qwen2.5-VL-3B` Direct (`4.87–5.05` BPE tokens) and **`4.17%` / `2.08%`** on `Qwen2.5-VL-7B` Direct (`20.0%` at $N=3$, `2.5%` at $N=5$, `0.0%` at $N \in \{7,9\}$), proving that the $N_{\text{img}} \ge 5$ failure is a **zero-scratchpad single-forward-pass arithmetic bottleneck**, not a visual reading failure.

### Table 3: Study 2 Zero-Scratchpad Direct QLoRA (`2.59` BPE Tokens, `max_new_tokens=16`, Strict Scoring)

| Study 2 Stratum | Trials ($K$ Clusters) | `Model A` (`I-Idx`, mean ± SD) | `Model B` (`B-Idx`, mean ± SD) | $\Delta$ `[95% Cluster CI]` | $p_{\text{clust}}$ ($p_{\text{Holm}}$) | TOST $p_{\pm 3\text{pp}}$ |
|---|---:|---:|---:|---:|---:|---:|
| **Inline chains (`svhn` + `prog`)** | 480 ($K=80$) | **10.62% ± 0.63%** | 8.33% ± 1.44% | +2.29 pp `[+0.00, +4.79]` | 0.119 (0.357) | 0.296 |
| `svhn_arith` (exploratory) | 240 ($K=40$) | **6.67% ± 0.72%** | 2.50% ± 1.25% | +4.17 pp `[+0.83, +8.33]` | 0.047 (explor.) | 0.733 |
| `visual_program` (exploratory) | 240 ($K=40$) | **14.58% ± 0.72%** | 14.17% ± 1.91% | +0.42 pp `[-3.33, +4.17]` | 1.000 (explor.) | 0.084 |
| `receipt_audit` (gallery control) | 240 ($K=40$) | 1.67% ± 0.72% | **3.33% ± 1.44%** | -1.67 pp `[-4.58, +0.83]` | 0.398 (explor.) | 0.180 |
| **All 3 tasks (in-layout)** | 720 ($K=120$) | **7.64% ± 0.48%** | 6.66% ± 1.44% | +0.98 pp `[-0.97, +2.92]` | 0.419 (explor.) | **0.024\*** |

### 5.2 Study 3 CoT Scratchpads, Conditional Operand Analysis, & Oracle CoT (`K = 120` Clusters)
Study 3 pairs all $216$ training and $n=240$ ($K=120$) evaluation items **1:1 bit-for-bit** with Study 2, changing the training target to a layout-neutral structured CoT scratchpad (`Operands: #1=v1, ... \n Step 1: ... \n Answer: y`, `max_new_tokens = 192`). Under strict terminal `Answer:` parsing (`allow_cot_fallback=False`; Figure 1, Table 4):

![Figure 1: Scaling Across N_img on Inline Operator Tasks Including Lossless Oracle Text-Only CoT, and Study 3 CoT Accuracy by Task Structure.](figures/fig1_cot_breakthrough_and_dissociation.png)

*Figure 1: **(a)** Inline operator accuracy (`svhn_arith` + `visual_program`, $n=160, K=80$) across $N_{\text{img}} \in \{3,5,7,9\}$ under strict parsing, comparing Study 2 Direct QLoRA (`2.6` BPE tokens), Study 3 CoT QLoRA (`86.4` BPE tokens), lossless **Oracle Text-Only CoT** (`Qwen2.5-VL-3B`, `0%` visual OCR error), and `Gemini 3.5 Flash` CoT. **(b)** Study 3 CoT accuracy across all three task structures ($n=240, K=120$).*

### Table 4: Study 3 Structured CoT & Oracle Text-Only Results ($n=240, K=120$ Clusters; Strict Terminal Scoring)

| Condition (`hard max_new_tokens`) | Mean BPE Tok | Final Acc | Op. Exact | `svhn` | `prog` | `receipt` | OOD $N=7 / 9$ | Swaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base3b_cot_batched_none` (`192`) | 145.9 | 14.6% | 5.4% | 3.8% | 22.5% | 17.5% | 6.7% / 1.7% | 3.3% |
| `base3b_cot_interleaved_none` (`192`) | 153.9 | **37.1%** | 0.8% | **6.2%** | **37.5%** | **67.5%** | **45.0% / 40.0%** | **1.2%** |
| `base3b_cot_batched_idx` (`192`) | 150.1 | 39.2% | 11.2% | 3.8% | 46.2% | 67.5% | 41.7% / 30.0% | 0.8% |
| `base3b_cot_interleaved_idx` (`192`) | 158.0 | **44.6%** | 2.9% | **10.0%** | **47.5%** | **76.2%** | **51.7% / 41.7%** | **0.4%** |
| **`Oracle Text-Only 3B CoT · B-Idx` (`192`)** | 161.0 | 29.6% | — | 8.8% | 75.0% | 5.0% | `inline`: 25.0% / 25.0% | — |
| **`Oracle Text-Only 3B CoT · I-Idx` (`192`)** | 151.8 | **47.1%** | — | **36.2%** | **88.8%** | **16.2%** | `inline`: **35.0% / 42.5%** | — |
| **Model A-CoT (`I→I`, 3 seeds, `192`)** | **86.1** | **66.0% ± 0.2%** | **85.0%** | 40.4% | **57.5%** | **100.0%** | **43.9% / 33.3%** | **0.0%** (`0/720`) |
| **Model B-CoT (`B→B`, 3 seeds, `192`)** | 86.6 | 65.4% ± 1.1% | 84.0% | **40.8%** | **57.5%** | 97.9% | 42.2% / 31.1% | 0.6% (`4/720`) |
| `Gemini 3.5 Flash` (`B-None` / `I-None`, `2048`) | 127.8 / 121.0 | **81.2% / 81.2%** | 57.9% / 57.1% | 80.0% / **81.2%** | **63.8%** / 62.5% | **100% / 100%** | 73.3–78.3% | 0.4% / **0.0%** |
| `Gemini 3.5 Flash` (`B-Idx` / `I-Idx`, `2048`) | 128.4 / 114.6 | **85.0%** / 83.8% | 49.6% / **50.8%** | 86.2% / **88.8%** | **68.8%** / 62.5% | **100% / 100%** | 75.0–83.3% | **0.0% / 0.0%** |

1. **Exact `33.3×` BPE Token Trade-Off & Formal TOST Equivalence:** Notice that the CoT QLoRA comparison changes both supervision format (intermediate operand+step targets) and inference length (`86.37 ± 31.95` vs. `2.59 ± 0.76` BPE tokens = **`33.35×` exact BPE token ratio**). Together, this training-and-inference protocol lifts `Qwen2.5-VL-3B` from `7.64%` to **`65.97% ± 0.24%`** (`93.1%` at $N_{\text{img}}=5$) and establishes **formal Schuirmann TOST equivalence within $\pm 3.0$ pp** between `Model A-CoT` and `Model B-CoT` both overall ($\Delta = +0.55$ pp, 90% cluster CI `[-0.56, +1.67]` pp, **$p_{\text{TOST}(\pm 3\text{pp})} = 0.00024$**) and on inline operator chains (`48.96%` vs. `49.17%`, $\Delta = -0.21$ pp, 90% CI `[-1.67, +1.25]` pp, **$p_{\text{TOST}(\pm 3\text{pp})} = 0.0009$**). By contrast, zero-shot unadapted `Qwen2.5-VL-3B` CoT without `[IMG_k]` tags still shows a **`+22.5` pp** inline advantage (`37.1%` vs. `14.6%`, $p_{\text{clust}} = 0.0001$, **$p_{\text{Holm}} = 0.001$**), while `Gemini 3.5 Flash` CoT (`~9.1–10.7s` API latency) is **TOST-equivalent within $\pm 5.0$ pp** (`I-Idx` vs. `B-Idx`: $-1.25$ pp, 90% CI `[-4.58, +2.08]` pp, $p_{\text{TOST}(\pm 5\text{pp})} = 0.038$; `I-None` vs. `B-None`: $0.00$ pp, 90% CI `[-3.33, +3.75]` pp, $p_{\text{TOST}(\pm 5\text{pp})} = 0.013$), though its 90% CIs are slightly too wide to prove $\pm 3.0$ pp equivalence ($p_{\text{TOST}(\pm 3\text{pp})} \in [0.089, 0.20]$).
2. **Conditional Accuracy $\Pr(\text{Correct}\mid\text{Operands Exact})$ & Oracle CoT Isolate Arithmetic Drift:** Rather than inferring arithmetic drift solely from operand extraction rates, we compute final accuracy *conditional* on 100% exact operand extraction in `Model A-CoT`: on ID inline chains ($N_{\text{img}} \in \{3,5\}$), `222 / 240` (`92.5%`) extract all operands accurately and **$\Pr(\text{Correct}\mid\text{Operands Exact}) = \mathbf{97.30\%}$** (`5.56%` when operands err). On OOD inline chains ($N_{\text{img}} \in \{7,9\}$), `150 / 240` (`62.5%`) extract all 7 or 9 visual operands with zero perceptual or binding errors, yet **$\Pr(\text{Correct}\mid\text{Operands Exact})$ drops to `12.00%`** (`0.0%` when operands err) due to multi-step LLM arithmetic drift and 192-token cap truncation on 9-step multiplications. Lossless **Oracle Text-Only CoT** (`Qwen2.5-VL-3B`) independently confirms both effects: inline oracle accuracy reaches `90.0%` ($N=3$) and `82.5%` ($N=5$) before dropping to `35.0%` ($N=7$) and `42.5%` ($N=9$), AND hoisting lossless text operands into a prefix `[IMG_k]` table costs **`-17.5` pp even in pure text** (`47.1%` vs. `29.6%`, $p_{\text{clust}} = 0.0001$; `33.3%` vs. `21.2%` on `7B`, $p_{\text{clust}} = 0.0005$).
3. **Inline Document Headers Reduce Cross-Receipt Swaps Under CoT (`p_Holm = 0.0234`):** Across all 6 trained CoT QLoRA adapters, evaluating on interleaved `Receipt k: [IMG_k] <vis_k>` test inputs yields **`100.0%` (`480/480`, `0` observed swaps on the evaluated set)** versus `97.08%` (`466/480`) on batched prefix test inputs ($+2.92$ pp, 95% cluster CI `[+1.25, +5.21]` pp; $9:0$ discordant clusters across $K=40$, $p_{\text{clust}} = 0.0039$, **$p_{\text{Holm}} = 0.0234$**).

---

## 6. Study 5, Expanded `MuirBench` ($n=720$), and Within-Model Reasoning Budgets

### 6.1 Study 5 ($n=240, K=120$ Pairs) & High-Power Expansion ($n=720, K=360$ Pairs)
To test real-world natural-image generalization and resolve whether a residual physical-layout advantage survives explicit `[IMG_k]` indexing at higher statistical power, we evaluate `MuirBench` (F. Wang et al., 2025 [22]) both on Study 5's balanced `20/task` slice ($n=240, K=120$ counterpart pairs: `124` `inline_interleaved` [$K=62$] + `116` `contiguous_gallery` controls [$K=58$]) and on an expanded **`60/task` balanced 12-task slice ($n=720, K=360$ pairs: `358` `inline_interleaved` [$K=179$] + `362` `contiguous_gallery` controls [$K=181$])** (Figure 3, Table 5).

![Figure 3: Study 5 MuirBench Layout Gain by Topology (n=240) and High-Power Expanded MuirBench (n=720) with 95% Cluster Bootstrap CIs.](figures/fig3_muirbench_realworld_dissociation.png)

*Figure 3: **(a)** Study 5 ($n=240, K=120$ pairs) accuracy gain ($\text{Interleaved} - \text{Batched}$) across five models stratified by human prompt topology (`**` denotes $p_{\text{clust}} < 0.01$). **(b)** High-power $3\times$ expanded `MuirBench` ($n=720, K=360$ pairs; error bars show 95% cluster-bootstrap CIs), demonstrating that `Qwen2.5-VL-3B` retains a significant `+7.0` pp inline-task gain even after `[IMG_k]` indexing ($p_{\text{clust}} = 0.0077, p_{\text{Holm}} = 0.0385$), whereas `Qwen2.5-VL-7B` closes the tagged gap (`-0.3` pp).*

### Table 5: Real-World `MuirBench` Factorial Results & Direct Topology Interactions ($n=240$ and Expanded $n=720$)

| Dataset & Model | Indexing | Inline Tasks (`I` vs `B`, $\Delta$, $p_{\text{clust}}$) | Gallery Controls (`I` vs `B`, $\Delta$, TOST $p_{\pm 5\text{pp}}$) | Direct Interaction $\Delta_{\text{inl}} - \Delta_{\text{gal}}$ (`95% CI`, $p_{\text{inter}}$) |
|---|---|---|---|---|
| **`MuirBench-240`** · `Qwen2.5-VL-3B` | `none` | **49.2% vs 32.3%** (**+16.9 pp**, **$0.0026$**, $p_{\text{Holm}}=0.020$) | 38.8% vs 33.6% (+5.2 pp, TOST $0.53$) | **+11.8 pp** `[+0.0, +23.4]` ($p = 0.061$) |
| **`MuirBench-240`** · `Qwen2.5-VL-3B` | `[IMG_k]` | **48.4% vs 44.4%** (+4.0 pp, $0.40$) | 37.1% vs 33.6% (+3.5 pp, TOST $0.35$) | +0.6 pp `[-10.4, +11.6]` ($p = 0.92$) |
| **`MuirBench-240`** · `LLaVA-Inter.-7B` | `none` | **38.7% vs 24.2%** (**+14.5 pp**, **$0.0025$**, $p_{\text{Holm}}=0.020$) | 34.5% vs 33.6% (+0.9 pp, **TOST $0.031\***) | **+13.7 pp** `[+3.8, +22.8]` (**$p = 0.0092\*\*$**) |
| **`MuirBench-240`** · `LLaVA-Inter.-7B` | `[IMG_k]` | **38.7% vs 37.9%** (+0.8 pp, $1.00$) | 35.3% vs 31.9% (+3.5 pp, TOST $0.28$) | -2.6 pp `[-11.8, +6.6]` ($p = 0.59$) |
| **`MuirBench-240`** · `Gemini 3.5 Flash` | `none` | 82.3% vs 83.9% (-1.6 pp, $0.69$) | 77.6% vs 79.3% (-1.7 pp, **TOST $0.031\***) | +0.1 pp `[-4.9, +5.1]` ($p = 1.00$) |
| **`MuirBench-240`** · `Gemini 3.5 Flash` | `[IMG_k]` | 83.1% vs 83.9% (-0.8 pp, $1.00$) | 78.4% vs 76.7% (+1.7 pp, TOST $0.12$) | -2.5 pp `[-8.7, +3.5]` ($p = 0.46$) |
| **`Expanded-720`** · **`Qwen2.5-VL-3B`** | **`none`** | **48.6% vs 32.7%** (**+15.9 pp**, **$0.0001$**, **$p_{\text{Holm}}=0.001$**) | 38.7% vs 35.6% (+3.0 pp, TOST $0.11$) | **+12.9 pp** `[+6.5, +19.8]` (**$p = 0.0005\*\*\*$**) |
| **`Expanded-720`** · **`Qwen2.5-VL-3B`** | **`[IMG_k]`** | **50.8% vs 43.9%** (**+7.0 pp**, **$0.0077$**, **$p_{\text{Holm}}=0.0385$**) | 38.4% vs 36.5% (+1.9 pp, **TOST $0.011\***) | +5.1 pp `[-0.3, +10.6]` ($p = 0.071$) |
| **`Expanded-720`** · `Qwen2.5-VL-7B` | `none` | **53.4% vs 50.6%** (+2.8 pp, $0.28$) | 43.1% vs 42.3% (+0.8 pp, **TOST $0.0098\*\***) | +2.0 pp `[-3.9, +7.5]` ($p = 0.51$) |
| **`Expanded-720`** · `Qwen2.5-VL-7B` | `[IMG_k]` | 53.9% vs **54.2%** (-0.3 pp, $1.00$) | 41.2% vs 42.0% (-0.8 pp, **TOST $0.0015\*\***) | +0.6 pp `[-5.0, +5.9]` ($p = 0.92$) |
| **`Expanded-720`** · `SmolVLM2-2.2B` | `none` | **23.7% vs 19.8%** (+3.9 pp, $0.13$) | 32.9% vs 29.6% (+3.3 pp, TOST $0.21$) | +0.6 pp `[-5.3, +7.0]` ($p = 0.86$) |
| **`Expanded-720`** · `SmolVLM2-2.2B` | `[IMG_k]` | 20.4% vs 20.4% (0.0 pp, $1.00$) | 30.4% vs 29.3% (+1.1 pp, **TOST $0.033\***) | -1.1 pp `[-7.2, +5.0]` ($p = 0.79$) |

**Three Findings from Real-World `MuirBench` ($n=240$ and $n=720$):**
1. **High-Power Confirmation of Tagged Inline Advantage at `3B` vs. Scale Resolution at `7B`:** On $n=720$ ($K=179$ inline pairs), `Qwen2.5-VL-3B` retains a statistically significant **`+7.0` pp inline advantage even when both layouts include `[IMG_k]` tags** (`50.8%` vs. `43.9%`, 95% cluster CI `[+2.2, +11.7]` pp, $p_{\text{clust}} = 0.0077$, surviving family-wise Holm–Bonferroni correction at **$p_{\text{Holm}} = 0.0385$**), whereas `Qwen2.5-VL-7B` (`53.9%` vs. `54.2%`, $-0.3$ pp) and `SmolVLM2-2.2B` (`20.4%` vs. `20.4%`, $0.0$ pp) exhibit no tagged layout gap.
2. **Direct Topology Interactions & Task-Composition Nuance:** Direct cluster-permutation tests of $\Delta_{\text{inline}} - \Delta_{\text{gallery}}$ confirm strong moderation by prompt topology on untagged `Qwen2.5-VL-3B` at $n=720$ (**`$+12.9` pp**, 95% CI `[+6.5, +19.8]` pp, **$p_{\text{interaction}} = 0.0005$**) and `LLaVA-Interleave-7B` at $n=240$ (**`$+13.7` pp**, 95% CI `[+3.8, +22.8]` pp, **$p_{\text{interaction}} = 0.0092$**), while `[IMG_k]`-tagged gallery controls are formally **TOST-equivalent within $\pm 5.0$ pp** across `3B`, `7B`, and `2.2B` ($p_{\text{TOST}} \in [0.0015, 0.033]$). Restricting strictly to the three mixed-topology tasks (`Difference Spotting`, `Image-Text Matching`, `Visual Grounding`, $n_{\text{inl}}=118, n_{\text{gal}}=62$ in `Expanded-720`) yields a positive but non-significant within-task stratified difference on untagged `Qwen2.5-VL-3B` (`+6.1` pp, $p_{\text{within}} = 0.43$), indicating that in `MuirBench` prompt topology naturally co-varies with task family (e.g., geographic/diagram option matching vs. temporal frame ordering).

### 6.2 Within-Model Reasoning-Budget Study on `MuirBench` (`Exp D`, Identical T4 Hardware)
To isolate inference-time reasoning cost without comparing local open-weight forward passes against proprietary cloud API wall-clock times, we evaluate `Qwen2.5-VL-3B` and `Qwen2.5-VL-7B` on the exact same `240` `MuirBench` items under **Direct MCQ (`max_new_tokens=32`)** versus **Zero-Shot CoT (`max_new_tokens=256`)** on the same T4 GPU and batching (Figure 4b, Table 6):

![Figure 4: Accuracy vs. Exact Tokenizer Output Length on Studies 2-3 and Within-Model Direct vs. CoT Reasoning on MuirBench.](figures/fig4_three_regime_synthesis.png)

*Figure 4: **(a)** Unified Study 2–3 accuracy ($n=240, K=120$) plotted against **exact tokenizer-measured BPE / candidate output tokens**. **(b)** Within-model Direct MCQ vs. Zero-Shot CoT inline-task accuracy ($K=62$ pairs) on `Qwen2.5-VL-3B` and `Qwen2.5-VL-7B` measured on identical T4 hardware.*

### Table 6: Within-Model Reasoning-Budget Trade-Off on `MuirBench` ($n=240, K=120$ Pairs; Identical T4 Hardware)

| Model & Indexing | Protocol (`max_new`) | Mean BPE Tok (`I` / `B`) | T4 Latency/Item (`I` / `B`) | Inline Tasks (`K=62`) `I` vs `B` ($\Delta$, $p_{\text{clust}}$) | Overall (`K=120`) `I` vs `B` ($\Delta$) |
|---|---|---:|---:|---|---|
| `Qwen2.5-VL-3B` · `none` | **Direct** (`32`) | 1.0 / 1.2 | `1.13s / 1.14s` | **48.4% vs 31.5%** (**+16.9 pp**, **$0.0024$**) | **44.2% vs 32.5%** (+11.7 pp) |
| `Qwen2.5-VL-3B` · `none` | **CoT** (`256`) | 76.6 / 107.0 | `2.64s / 3.00s` (`2.5×`) | **51.6% vs 33.1%** (**+18.6 pp**, **$0.0015$**) | **45.8% vs 32.1%** (+13.8 pp) |
| `Qwen2.5-VL-3B` · `[IMG_k]` | **Direct** (`32`) | 1.0 / 1.1 | `1.14s / 1.15s` | **48.4% vs 44.4%** (+4.0 pp, $0.42$) | **42.5% vs 39.2%** (+3.3 pp) |
| `Qwen2.5-VL-3B` · `[IMG_k]` | **CoT** (`256`) | 102.8 / 123.1 | `2.98s / 3.22s` (`2.7×`) | **46.8% vs 44.4%** (+2.4 pp, $0.72$) | 38.3% vs **39.6%** (-1.3 pp) |
| `Qwen2.5-VL-7B` · `none` | **Direct** (`32`) | 3.0 / 3.0 | `1.70s / 1.71s` | **53.2% vs 45.2%** (+8.1 pp, $0.10$) | **49.6% vs 45.8%** (+3.8 pp) |
| `Qwen2.5-VL-7B` · `none` | **CoT** (`256`) | 82.0 / 138.7 | `4.30s / 6.02s` (`3.0×`) | 55.6% vs **60.5%** (-4.8 pp, $0.41$) | 53.8% vs **55.8%** (-2.1 pp) |
| `Qwen2.5-VL-7B` · `[IMG_k]` | **Direct** (`32`) | 3.0 / 3.0 | `1.72s / 1.73s` | **53.2% vs 48.4%** (+4.8 pp, $0.40$) | **48.3% vs 45.4%** (+2.9 pp) |
| `Qwen2.5-VL-7B` · `[IMG_k]` | **CoT** (`256`) | 90.7 / 154.8 | `4.54s / 6.65s` (`3.2×`) | **57.3% vs 57.3%** (**0.0 pp**, $1.00$) | **54.6% vs 51.7%** (+2.9 pp) |

Table 6 cleanly separates what "uses CoT" can and cannot accomplish:
- **Reasoning Tokens Require Either Symbolic `[IMG_k]` Anchors or Sufficient Model Scale:** On `Qwen2.5-VL-3B`, spending `77–107` BPE CoT tokens (`2.5×` latency) *without* `[IMG_k]` tags leaves the untagged prefix-hoisting penalty completely intact (`51.6%` vs. `33.1%`, **`+18.6` pp**, $p_{\text{clust}} = 0.0015$), whereas *with* `[IMG_k]` tags CoT eliminates the overall gap (`38.3%` vs. `39.6%`). At the `7B` scale (`Qwen2.5-VL-7B`), CoT (`82–155` BPE tokens, `2.5×–3.8×` latency; notably batched prompts require `55–70%` *more* generated CoT tokens than interleaved prompts to verbalize cross-referencing!) lifts untagged batched inline accuracy from `45.2%` to **`60.5%`** (`+15.3` pp) and equalizes `[IMG_k]`-tagged inline accuracy (`57.3%` vs. `57.3%`).

---

## 7. Synthesis, Limitations, and Practical Recommendations

### 7.1 Empirical Organizing Framework
Taken together, our `37,320` evaluations support a restrained, actionable empirical synthesis: **preserving inline image placement materially improves performance when explicit symbolic indexing is absent, and on smaller (`3B`) models continues to provide a statistically significant (`+7.0` to `+10.5` pp) benefit even after explicit `[IMG_k]` indexing on inline-structured tasks; its residual benefit diminishes at larger model scales (`7B` indexed Direct MCQ) or when structured verbalized reasoning is paired with `[IMG_k]` pointers (at `2.5×–3.8×` inference latency and `~33×` BPE token cost), except for multi-document header binding (`receipt_audit`, $+2.9$ pp, $p_{\text{Holm}} = 0.0234$).** Mechanistically, prefix hoisting penalizes zero-shot VLMs through *both* increased rotary boundary distance (`PosGap` intervention) and loss of leftward causal instruction context during image encoding (`batched_suffix` control).

### 7.2 Limitations
1. **Topology–Task Co-Variation in Natural Benchmarks:** While direct subgroup interaction tests ($\Delta_{\text{inline}} - \Delta_{\text{gallery}}$) are highly significant across `MuirBench` ($p = 0.0005$ on `3B` $n=720$; $p = 0.0092$ on `LLaVA-7B` $n=240$), human-authored inline and gallery prompts naturally concentrate in different task families, leaving within-mixed-task interaction tests modestly powered ($n_{\text{gal}}=62$ across 3 mixed tasks).
2. **Multi-Step LLM Arithmetic Drift & Generation Caps:** Both conditional CoT analysis ($\Pr(\text{Correct}\mid\text{Operands Exact}) = 12.0\%$ at OOD $N_{\text{img}} \in \{7,9\}$) and lossless Oracle Text-Only controls show that 4-bit `3B`/`7B` decoders drift on 7-to-9-step integer arithmetic without external calculator tools.
3. **Deliberate 4-Bit Hardware Parity & Descriptive Cross-Architecture Profiles:** Uniform 4-bit NF4 quantization was deliberately enforced across all open-weight models (`2.2B`–`7B`) so zero-shot inference, QLoRA adapters, and full-sequence eager-attention probes fit on identical 16 GB T4 hardware without cross-GPU precision confounds; verifying whether full `bf16` precision alters the `3B`-vs.-`7B` tagged layout threshold or 7–9 step arithmetic drift remains useful future work on larger-VRAM GPUs. Likewise, while `PosGap` and `batched_suffix` establish causal mechanisms *within* `Qwen2.5-VL-3B`, cross-model attention differences remain descriptive across differing vision projectors and SFT mixtures, and closed APIs (`Gemini 3.5 Flash`) do not expose prefill attention tensors or hidden thought-token counts.

### 7.3 Practical Guidelines
Multimodal UIs, agent frameworks, and real-time streaming systems (OpenAI, 2026 [19]) should preserve inline image positions paired with explicit `[IMG_k]` tags (`I-Idx`)—capturing low-latency zero-shot gains on compact models without paying `2.5×–3.8×` CoT decoding latency—and run `input_ids` visual-span gap checks (`find_visual_token_spans`) to prevent HuggingFace `chat_template`s from silently hoisting `<image>` tokens to the turn prefix.

---

## Acknowledgments & AI Assistance Disclosure

In accordance with conference authorship and transparency policies, **Zion Sky** is the sole author responsible for the research design, experimental validation, and final manuscript. AI engineering and research assistance tools (Google DeepMind Antigravity) were used under the author's direction for harness implementation, Colab T4 job orchestration, statistical rescoring, and manuscript drafting; all code, raw JSONL logs, unit tests (`24/24`), and statistics (`runs/master_stats.json`) were verified deterministically.

---

## References

1. Alayrac, J.-B., Donahue, J., Luc, P., Miech, A., Barr, I., Hasson, Y., Lenc, K., Mensch, A., Millican, K., Reynolds, M., et al. (2022). *Flamingo: a Visual Language Model for Few-Shot Learning*. NeurIPS 35, 23716–23736.
2. Bai, S., Chen, K., Liu, X., Wang, J., Ge, W., Song, S., Dang, K., Wang, P., Wang, S., Tang, J., et al. (2025). *Qwen2.5-VL Technical Report*. arXiv:2502.13923.
3. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS 36.
4. Fu, X., Hu, Y., Li, B., Feng, Y., Wang, H., Lin, X., Roth, D., Smith, N. A., Ma, W.-C., & Krishna, R. (2024). *BLINK: Multimodal Large Language Models Can See but Not Perceive*. ECCV 2024 (arXiv:2404.12390).
5. Google DeepMind (2026). *Gemini 3.5 Flash Model Card and API Documentation* (`gemini-3.5-flash`, evaluated December 2026). https://ai.google.dev/gemini-api/docs/models.
6. Holm, S. (1979). *A Simple Sequentially Rejective Multiple Test Procedure*. Scandinavian Journal of Statistics 6(2), 65–70.
7. Huang, J., Liu, X., Song, S., Hou, R., Chang, H., Lin, J., & Bai, S. (2026). *Revisiting Multimodal Positional Encoding in Vision-Language Models*. ICLR 2026 (arXiv:2510.23095).
8. Huang, W., Chen, S., Xie, Z., Cao, S., Tang, S., Shen, Y., Yin, Q., Hu, W., Wang, X., Tang, Y., et al. (2026). *Interleaving Reasoning for Better Text-to-Image Generation*. ICLR 2026 (arXiv:2509.06945).
9. Jiang, D., He, X., Zeng, H., Wei, C., Ku, M., Liu, Q., & Chen, W. (2024). *MANTIS: Interleaved Multi-Image Instruction Tuning*. TMLR (arXiv:2405.01483).
10. Laurençon, H., Saulnier, L., Tronchon, L., Bekman, S., Singh, A., Lozhkov, A., Wang, T., Karamcheti, S., Rush, A. M., Kiela, D., Cord, M., & Sanh, V. (2023). *OBELICS: An Open Web-Scale Filtered Dataset of Interleaved Image-Text Documents*. NeurIPS Datasets and Benchmarks Track 36.
11. Lee, M., Park, Y., Hwang, D., Kim, Y., Oh, S. J., & Choe, J. (2026). *Enhancing Multi-Image Understanding through Delimiter Token Scaling*. ICLR 2026 (arXiv:2602.01984).
12. Li, B., Zhang, Y., Guo, D., Zhang, R., Li, F., Zhang, H., Zhang, K., Li, Y., Liu, Z., & Li, C. (2024). *LLaVA-OneVision: Easy Visual Task Transfer*. TMLR (arXiv:2408.03326).
13. Li, F., Zhang, R., Zhang, H., Zhang, Y., Li, B., Li, W., Ma, Z., & Li, C. (2024). *LLaVA-NeXT-Interleave: Tackling Multi-image, Video, and 3D in Large Multimodal Models*. arXiv:2407.07895.
14. Marafioti, A., Zohar, O., Farré, M., Noyan, M., Bakouch, E., Cuenca, P., Zakka, C., Ben Allal, L., Lozhkov, A., Tazi, N., et al. (2025). *SmolVLM: Redefining Small and Efficient Multimodal Models*. arXiv:2504.05299.
15. McNemar, Q. (1947). *Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages*. Psychometrika 12(2), 153–157.
16. Meng, F., Wang, J., Li, C., Lu, Q., Tian, H., Liao, J., Zhu, X., Dai, J., Qiao, Y., Luo, P., Zhang, K., & Shao, W. (2025). *MMIU: Multimodal Multi-image Understanding for Evaluating Large Vision-Language Models*. ICLR 2025 (arXiv:2408.02718).
17. Netzer, Y., Wang, T., Coates, A., Bissacco, A., Wu, B., & Ng, A. Y. (2011). *Reading Digits in Natural Images with Unsupervised Feature Learning*. NIPS Workshop on Deep Learning and Unsupervised Feature Learning.
18. Schuirmann, D. J. (1987). *A Comparison of the Two One-Sided Tests Procedure and the Power Approach for Assessing the Equivalence of Average Bioavailability*. Journal of Pharmacokinetics and Biopharmaceutics 15(6), 657–680.
19. OpenAI (2026). *Meet Skydive*. OpenAI Product Release, December 14, 2026. https://openai.com/index/meet-skydive/.
20. Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. Neurocomputing 568, 127063.
21. Suhr, A., Zhou, S., Zhang, A., Zhang, I., Bai, H., & Artzi, Y. (2019). *A Corpus for Reasoning about Natural Language Grounded in Photographs*. ACL 2019, 6418–6428.
22. Wang, F., Fu, X., Huang, J. Y., Li, Z., Liu, Q., Liu, X., Ma, M. D., Xu, N., Zhou, W., Zhang, K., et al. (2025). *MuirBench: A Comprehensive Benchmark for Robust Multi-image Understanding*. ICLR 2025 (arXiv:2406.09411).
23. Wang, P., Bai, S., Tan, S., Wang, S., Fan, Z., Bai, J., Chen, K., Liu, X., Wang, J., Ge, W., et al. (2024). *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution*. arXiv:2409.12191.
24. Wang, Z., Xiang, X., Sun, Y., Li, Y., Zhang, Y., Zeng, Y., Li, F., & Zuo, W. (2026). *Deeply Interleaved Text-Image Contexts for Multimodal LLMs Assessment (TIC-Bench)*. arXiv:2609.02573.
25. Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q. V., & Zhou, D. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*. NeurIPS 35, 24824–24837.
26. Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). *Efficient Streaming Language Models with Attention Sinks*. ICLR 2024.
27. Yang, W., Zhu, S., & Huang, Z. (2026). *Position: Your VLM May Not Be Thinking with Interleaved Images*. ICML 2026 Position Paper Track.
28. Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). *Sigmoid Loss for Language Image Pre-Training*. ICCV 2023, 11975–11986.
29. Zhu, W., Hessel, J., Awadalla, A., Gadre, S. Y., Dodge, J., Fang, A., Yu, Y., Schmidt, L., Wang, W. Y., & Choi, Y. (2023). *Multimodal C4: An Open, Billion-scale Corpus of Images Interleaved with Text*. NeurIPS 36.
