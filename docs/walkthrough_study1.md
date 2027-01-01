# Walkthrough: one Study 1 result, from raw log to p-value

This takes one headline number and rebuilds it by hand, with nothing but Python's standard library. Do it
yourself, without the helper scripts or an AI assistant. If you can do every step and answer the questions
at the end, you understand this result well enough to defend it.

**The claim:** with `[IMG_k]` labels in both layouts, zero-shot `Qwen2.5-VL-3B` gets **47.9%** when images
are inline and **37.9%** when they're hoisted (stored scores), and the difference is statistically
significant.

The two raw files:

- `runs/t4_massive_results/evals/base_interleaved_idx.jsonl` (inline)
- `runs/t4_massive_results/evals/base_batched_idx.jsonl` (hoisted)

Each line is one model answer, stored as JSON.

---

## Step 1: Look at one row

```python
import json
rows = [json.loads(line) for line in open("runs/t4_massive_results/evals/base_interleaved_idx.jsonl", encoding="utf-8")]
print(len(rows))
print({k: rows[0][k] for k in ("sample_id", "task_type", "n_images", "permutation_seed", "expected_answer", "prediction", "exact_match")})
```

**Check:** `len(rows)` is **380**. Look at the fields: `expected_answer` is the right answer, `prediction` is
what the model said, and `exact_match` is whether it was graded correct.

## Step 2: Find out why there are 380 rows, not 190

```python
from collections import Counter
print(Counter(r["permutation_seed"] for r in rows))
```

**Check:** 190 rows with `None` and 190 with `101`. The `101` rows are the same problems with the images
shuffled. Now see whether the answer key changed when the images moved:

```python
orig = {r["sample_id"]: r for r in rows if r["permutation_seed"] is None}
shuf = {r["sample_id"]: r for r in rows if r["permutation_seed"] == 101}
same = sum(orig[s]["expected_answer"] == shuf[s]["expected_answer"] for s in orig)
print(same, "of", len(orig), "shuffled items kept the original answer key")
```

**Check:** 190 of 190. The images were re-ordered but the answers weren't, so any question whose answer
depends on image order is now graded against the wrong answer. That's why only the 190 `None` rows count.

## Step 3: Compute each accuracy

```python
def clean(path):
    rs = [json.loads(l) for l in open(path, encoding="utf-8")]
    return {r["sample_id"]: bool(r["exact_match"]) for r in rs if r["permutation_seed"] is None}

inline = clean("runs/t4_massive_results/evals/base_interleaved_idx.jsonl")
hoisted = clean("runs/t4_massive_results/evals/base_batched_idx.jsonl")
print(sum(inline.values()), "/", len(inline))    # 91 / 190
print(sum(hoisted.values()), "/", len(hoisted))  # 72 / 190
```

**Check:** 91/190 = 47.9% and 72/190 = 37.9%.

## Step 4: Build the 2×2 table

The same 190 problems were answered under both layouts, so this is a **paired** comparison. Count each
combination:

```python
both     = sum(inline[s] and hoisted[s] for s in inline)
only_in  = sum(inline[s] and not hoisted[s] for s in inline)
only_ho  = sum(hoisted[s] and not inline[s] for s in inline)
neither  = sum(not inline[s] and not hoisted[s] for s in inline)
print(both, only_in, only_ho, neither)
```

**Check:** only-inline = **22**, only-hoisted = **3**. The four numbers add up to 190.

## Step 5: Compute the McNemar p-value by hand

Problems that both layouts got right, or both got wrong, say nothing about which layout is better. Only the
25 problems where they disagree matter. If layout made no difference, each disagreement would be a coin
flip: 50% chance it favours inline. So the question is how likely 22 or more heads out of 25 are from a
fair coin (doubled, because the test is two-sided).

```python
from math import comb
n, k = only_in + only_ho, min(only_in, only_ho)
p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n
print(n, k, p)
```

**Check:** p ≈ **0.000157**. A split that lopsided would happen by chance less than 2 times in 10,000.

## Step 6: Why the paper says 37.4%, not 37.9%

The paper re-grades every answer with a stricter parser. For example, it won't count `"3 - 6 = -3"` as
correct when the answer is `3`, because the model's final answer is −3. Find the one hoisted row that
changes:

```python
import sys; sys.path.insert(0, ".")
from core.providers.hf_probe import classify_prediction
rs = [json.loads(l) for l in open("runs/t4_massive_results/evals/base_batched_idx.jsonl", encoding="utf-8")]
for r in rs:
    if r["permutation_seed"] is None:
        strict, _ = classify_prediction(r["prediction"], r["expected_answer"], [], answer_mode="direct")
        if strict != r["exact_match"]:
            print(r["sample_id"], repr(r["prediction"]), "expected", r["expected_answer"])
```

That single change gives 71/190 = 37.4%, and the disagreement table becomes 23 vs 3 (p ≈ 0.000088).

---

## Be ready to explain, without notes

1. Why is it wrong to average all 380 rows?
2. Why does `visual_diff` score the same shuffled and unshuffled, while `attr_swap` collapses?
3. Why McNemar instead of comparing two separate percentages?
4. Why are the 165 problems where both layouts agreed (both right or both wrong) ignored by the test?
5. This result is on synthetic puzzles with one 3B model. What would you need to show before claiming
   it holds for real photos, or for bigger models?
