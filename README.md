# inline-vlm-lab

**Does it matter where the images go in a prompt?**

When you paste images into most AI chat apps, the app quietly pulls them out of your sentence and stacks them at the top:

```text
What apps usually send:  [IMG_1] [IMG_2]  "what is this divided by this?"
What you actually meant: "what is [IMG_2] divided by [IMG_1]?"
```

This repo is a small, open study of that one question: if the images stay **inline**, where you put them, does a vision-language model answer better than when they're **hoisted** to the top? And does labelling each image (`[IMG_1]`, `[IMG_2]`, ...) make the difference go away? (Users regularly ask for this exact UI—either inline image chips or `@ref` tags—on forums like the [OpenAI Developer Community](https://community.openai.com/t/feature-request-inline-images-with-contextual-placement-inside-prompts/1392557); `apps/` includes a working inline-chip playground alongside the benchmarks.)

![MuirBench layout effects](paper/figures/fig3_muirbench_realworld_dissociation.png)

---

## What we found (and what we didn't)

**1. Without labels, hoisting hurts a lot.** If the images are stacked at the top and the text just says "this" and "that", small models get much worse. On `Qwen2.5-VL-3B`: 47.4% inline vs 26.8% hoisted on synthetic puzzles, and 48.6% vs 32.7% on real-photo questions from MuirBench. This is the clearest result in the repo.

**2. With labels, most of the gap closes, and it depends on the model.**
- `Qwen2.5-VL-3B`, synthetic puzzles: still **+10.5 points** inline (47.9% vs 37.4%, p < 0.001).
- `Qwen2.5-VL-3B`, real photos: **+7.0 points**, but treat this one as provisional. It wasn't significant at 240 questions (+4.0), and we grew the sample to 720 *after* seeing that. The 480 new questions do show it on their own (+8.1, p = 0.013), but it still needs a clean replication ([plan here](PREREGISTRATION.md)).
- `Qwen2.5-VL-7B`: **no reliable gap** once images are labelled (+3.2 synthetic, −0.3 real photos).

**3. Fine-tuning on inline prompts didn't reliably beat fine-tuning on hoisted ones.** The pooled difference was +2.3 points and not significant after correcting for multiple tests. With chain-of-thought fine-tuning the two layouts were statistically equivalent (within ±3 points).

**4. The model is sensitive to distance and to ordering, but we can't yet say which explains the hoisting penalty.** Artificially pushing images "further away" in position space (same tokens, same order) drops 3B accuracy from 48% to 26%, and putting the question *before* the stacked images recovers part of the loss. Both effects are real for this model. But those artificial gaps are unlike anything the model saw in training, so they show sensitivity, not the cause.

**5. One practical bug.** The official HuggingFace chat template for `llava-interleave-qwen-7b-hf` silently hoists every image to the top, even when you send them inline. Fixing it restored 14.5 points on inline real-photo tasks.

> Full write-up with every table and p-value: [`paper/inline_positional_grounding.md`](paper/inline_positional_grounding.md) (PDF: [`paper/latex/main.pdf`](paper/latex/main.pdf)).

---

## Check the numbers yourself

Every number comes from raw logs committed under `runs/`. One script recomputes the ones people ask about most:

```bash
uv run python scripts/audit_reviewer_checks.py   # writes runs/audit/REVIEWER_CHECKS.md
```

A note on Study 1: each raw log there has 380 rows, but only 190 are valid. The other 190 are shuffled copies whose answer keys were never updated (a bug, fixed from Study 2 on). [`runs/t4_massive_results/README.md`](runs/t4_massive_results/README.md) explains it, and [`docs/walkthrough_study1.md`](docs/walkthrough_study1.md) walks through the headline number by hand, from raw log to p-value.

---

## Related work worth reading

- Abhinandan et al. (2026), [*Ask Twice, Look Twice*](https://arxiv.org/abs/2607.15565), on whether the question should come before or after a single image. They find image-first usually wins; our multi-image result for question-first leans the other way, and we discuss why in the paper.
- Ianaro et al. (2026), [*Order Matters*](https://arxiv.org/abs/2608.10908), on position biases when models judge image sequences.

---

## What's inside

- `core/`: prompt compiler (inline vs hoisted, labelled vs not), model adapters, answer parsers, attention probe.
- `training/`: benchmark generators, T4-friendly QLoRA trainer, statistics and figures.
- `apps/`: a local playground where you can drop images inline as chips and A/B the layouts live.
- `runs/`: raw evaluation logs and reports for every study.
- `paper/`: the write-up, LaTeX source, and figures.

## Quickstart

```bash
uv sync --extra dev
uv run pytest -q

# Local inline-prompt playground (needs GEMINI_API_KEY in .env)
uv run uvicorn apps.server.main:app --host 127.0.0.1 --port 8787
cd apps/web && npm install && npm run dev
```

---

*Built by Zion Sky. AI assistants (Google Antigravity) helped write code, run Colab jobs, and draft text; design decisions and final claims are the author's. An outside reader's audit in January 2027 led to the corrections logged in [`CHANGELOG_REVIEW.md`](CHANGELOG_REVIEW.md).*
