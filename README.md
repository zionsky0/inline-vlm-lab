# inline-vlm-lab

**Inline Positional Grounding in Vision-Language Models: Factorial Sequence Compilation, Multi-Seed QLoRA Adaptation, and 36-Layer Attention Localization**

- **Full Research Paper:** [`paper/inline_positional_grounding.md`](paper/inline_positional_grounding.md)
- **Study 1 Clean Mechanistic Report (`N = 190` / arm, `N = 2..10`):** [`runs/t4_massive_results/clean_study1_report.md`](runs/t4_massive_results/clean_study1_report.md)
- **Study 2 Multi-Seed QLoRA + `7B` Cross-Scale Report (`3 seeds × 240` counterbalanced twins):** [`runs/v2_results/v2_report.md`](runs/v2_results/v2_report.md)

![Conserved Bimodal 36-Layer Entropy Compression](paper/figures/study1_2_mechanistic_replication.png)

---

## Headline Empirical Findings (`6,890` Model-Sample Evaluations)

1. **Zero-Shot Positional Binding Gain (`Qwen2.5-VL-3B-Instruct`, Study 1):** Physically interleaving visual spans inline boosts zero-shot exact-match accuracy from `37.9%` to **`47.9%`** even when both layouts carry unambiguous `[IMG_k]` tags (exact paired McNemar `22 vs. 3`, **`p = 1.57e-4`**; OOD `N=10`: **`47.5%` vs. `25.0%`**), and from `27.4%` to **`47.4%`** without tags (`41 vs. 3`, **`p = 1.62e-9`**).
2. **Task-Topology Dissociation Under 3-Seed QLoRA (Study 1 & Study 2):**
   - **Inline Syntactic Operators Win (`p = 0.0352` / `p = 0.0385`):** When non-commutative text operators (`plus`, `minus`, `times`, `-> Step k`) sit physically between visual operands, interleaved QLoRA (`Model A`) achieves **`2.3×` higher accuracy** than explicitly indexed batched QLoRA (`Model B`) on cluttered street-plate arithmetic (`svhn_arith`: `6.7% ± 0.7%` vs. `2.9% ± 1.9%`, `p = 0.0352`; Study 1 `arith_chain`: `24.0%` vs. `12.0%`), wins across combined sequential inline operator tasks (`12.5%` vs. `9.6%`, `p = 0.0385`), reduces seed-to-seed variance by **`3.8×`** (`SD 0.6%` vs. `2.3%`), and transfers more strongly across layouts (`p = 0.0386` on Study 1 compositional tasks).
   - **Boundary / Negative Conditions:** Single-card lookup saturates to `100.0%` under both layouts after QLoRA once explicit `[IMG_k]` tags are present, and post-gallery queries (`receipt_audit`, where the formula appears *after* all `N` images) show null layout sensitivity (`p = 0.6072`).
3. **Conserved Bimodal 36-Layer Attention Signature:** Memory-safe `O(Q_target × L)` eager-attention hooks localize entropy compression to two conserved depth bands across both studies and training regimes: **Band I (Early Multimodal Fusion, Layers 0–2; Layer 1 `ΔH = +0.118..+0.123`)** and **Band II (Mid-Network Cross-Modal Routing, Layers 13–20; Layers 14–15 `ΔH = +0.080..+0.151`)**.

---

## Repository Structure

- `paper/` — Full manuscript ([`inline_positional_grounding.md`](paper/inline_positional_grounding.md)) and publication figures (`paper/figures/`).
- `core/` — Layout-agnostic multimodal IR (`ir.py`), content-addressed asset store (`assets.py`), `2×2` factorial prompt compiler (`compiler.py`), Gemini API provider (`providers/gemini.py`), and memory-safe 36-layer sliced attention probe (`providers/hf_probe.py`).
- `training/` — Pinned 256-token/image QLoRA config (`config.py`), post-processor assistant-only `-100` loss masking (`masking.py`), T4 NF4 trainer (`train.py`), Study 1 suite & mechanistic analyzer (`dataset.py`, `suite.py`, `mechanistic_report.py`), and Study 2 counterbalanced no-ceiling 3-seed + 7B suite (`dataset_v2.py`, `suite_v2.py`).
- `apps/server/` & `apps/web/` — Local FastAPI loopback BFF (`127.0.0.1:8787`) + React/Vite/TipTap inline atomic image-chip editor with KaTeX rendering and `4×` factorial live experiment runner (`gemini-4-hydrogen`).
- `benchmarks/` & `tests/` — CLI benchmark runners and `17` unit/safeguard verification tests.
- `runs/` — Complete raw `.jsonl` evaluation logs, training step logs, and markdown/JSON statistical summaries for Study 1 (`runs/t4_massive_results/`) and Study 2 (`runs/v2_results/`).

---

## Quick Start & Reproduction

```bash
uv sync --extra dev
uv run pytest -v

# Regenerate Study 1 clean 36-layer mechanistic report & figures
uv run --with matplotlib python -m training.mechanistic_report

# Run Study 2 full 3-seed QLoRA + Qwen2.5-VL-7B sweep on a 16 GB GPU (e.g. Colab T4)
python -m training.suite_v2 --exp-root runs/v2_results --seeds 42 43 44 --epochs 2

# Launch interactive local lab (FastAPI + React/TipTap inline chip editor)
uv run uvicorn apps.server.main:app --host 127.0.0.1 --port 8787
cd apps/web && npm install && npm run dev
```
