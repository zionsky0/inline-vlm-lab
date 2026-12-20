# inline-vlm-lab

**Does putting images inline inside a sentence actually change how a Vision-Language Model thinks?**

When you paste images into most AI chat apps, the UI quietly strips them out of your sentence and dumps them into a gallery at the top of the prompt:

```text
What apps usually send:  [IMG_1] [IMG_2]  What is [IMG_1] divided by [IMG_2]?
What you actually meant: What is [IMG_1] divided by [IMG_2]?  (with each image right there)
```

`inline-vlm-lab` is an interactive lab and open-source study built to test whether **physical inline placement** actually helps VLMs reason better—or if explicit `[IMG_1]` tags are enough.

![Conserved 36-Layer Attention Compression](paper/figures/study1_2_mechanistic_replication.png)

---

## What We Found

Across `Qwen2.5-VL-3B` and `7B` (plus 9 QLoRA fine-tunes on Colab T4s), keeping images inline isn't just cleaner UX—it changes how the model routes attention:

- **Better zero-shot binding (+10% to +20%):** Even when both layouts have explicit `[IMG_1]..[IMG_N]` tags, keeping images inline lifts zero-shot accuracy from **37.9% → 47.9%** (and **47.5% vs. 25.0%** at 10 images). Without tags, batched prompts fall apart (**27.4%**) while inline barely flinches (**47.4%**).
- **It matters most when operators sit *between* images:** When text operators (`plus`, `minus`, `times`) weave between visual operands, inline QLoRA training **more than doubles** batched accuracy (**6.7% vs. 2.9%** on cluttered street-plate math; **24% vs. 12%** on arithmetic chains) and cuts run-to-run variance by **3.8×**. Force that same model back onto a batched prompt at test time, and its score collapses right back to **1.2%**.
- **When it *doesn't* matter:** If you're dumping a stack of receipts first and asking a question at the very end (`receipt_audit`), putting labels inline gives **no advantage** over a tagged prefix gallery.
- **You can see it inside the decoder:** Across all 36 layers of `Qwen2.5-VL-3B`, inline prompts consistently sharpen visual attention in two specific places—**early fusion (Layers 0–2)** and **mid-network routing (Layers 13–20)**.

> Want all the tables, p-values, and layer plots? Read the full write-up in [`paper/inline_positional_grounding.md`](paper/inline_positional_grounding.md).

---

## What's Inside

- `core/` — Layout-agnostic prompt IR, `2×2` compiler (`interleaved` vs. `batched_prefix` × tags), Gemini adapter, and a low-VRAM 36-layer attention probe.
- `training/` — T4-friendly 4-bit QLoRA trainer, counterbalanced benchmark generators, and statistical/plotting scripts.
- `apps/` — Local FastAPI + React/TipTap playground where you can paste images inline as chips and run live A/B comparisons.
- `paper/` — Full manuscript and figures.
- `runs/` — Saved Study 1 and Study 2 evaluation logs and reports.

---

## Quickstart

```bash
# Install & run the test suite
uv sync --extra dev
uv run pytest -v

# Launch the interactive inline prompt lab (requires GEMINI_API_KEY in .env)
uv run uvicorn apps.server.main:app --host 127.0.0.1 --port 8787
cd apps/web && npm install && npm run dev
```

To reproduce the Study 2 multi-seed QLoRA + `7B` sweep on a 16 GB GPU (like a Colab T4):

```bash
python -m training.suite_v2 --exp-root runs/v2_results --seeds 42 43 44 --epochs 2
```
