# Study 3 (v3_cot) — Chain-of-Thought Scratchpad Multi-Seed QLoRA & 7B Report

## 1. Per-Job CoT Results (`N = 240` Counterbalanced Clean Samples Each)

| Eval Job | Final Acc (95% CI) | Operand Exact | Operand Slot | `svhn_arith` | `visual_program` | `receipt_audit` | N=3 | N=5 | OOD N=7 | OOD N=9 | Swap Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base3b_cot_batched_idx` | 40.4% [34.2%, 47.5%] | 11.2% | 19.7% | 3.8% | 46.2% | 71.2% | 38.3% | 51.7% | 41.7% | 30.0% | 1.7% |
| `base3b_cot_batched_none` | 17.1% [12.9%, 21.7%] | 5.4% | 25.0% | 3.8% | 22.5% | 25.0% | 30.0% | 26.7% | 10.0% | 1.7% | 5.8% |
| `base3b_cot_interleaved_idx` | 44.6% [38.3%, 50.8%] | 2.9% | 8.1% | 10.0% | 47.5% | 76.2% | 33.3% | 51.7% | 51.7% | 41.7% | 0.8% |
| `base3b_cot_interleaved_none` | 38.3% [32.5%, 45.0%] | 0.8% | 5.8% | 6.2% | 37.5% | 71.2% | 26.7% | 40.0% | 46.7% | 40.0% | 1.2% |
| `base7b_cot_batched_idx` | 64.6% [58.8%, 70.8%] | 12.1% | 18.5% | 23.8% | 82.5% | 87.5% | 70.0% | 75.0% | 58.3% | 55.0% | 1.7% |
| `base7b_cot_batched_none` | 53.3% [47.1%, 59.6%] | 14.6% | 32.9% | 16.2% | 72.5% | 71.2% | 55.0% | 76.7% | 45.0% | 36.7% | 3.8% |
| `base7b_cot_interleaved_idx` | 56.2% [50.0%, 62.5%] | 18.3% | 24.8% | 26.2% | 45.0% | 97.5% | 70.0% | 70.0% | 50.0% | 35.0% | 0.8% |
| `base7b_cot_interleaved_none` | 62.1% [56.2%, 68.3%] | 11.7% | 18.5% | 33.8% | 53.8% | 98.8% | 68.3% | 65.0% | 60.0% | 55.0% | 0.4% |
| `model_a_cot_s42_in` | 68.8% [62.9%, 75.0%] | 85.4% | 96.9% | 42.5% | 63.7% | 100.0% | 95.0% | 93.3% | 51.7% | 35.0% | 0.0% |
| `model_a_cot_s42_xfer` | 63.7% [57.5%, 69.6%] | 80.0% | 94.5% | 38.8% | 62.5% | 90.0% | 88.3% | 86.7% | 46.7% | 33.3% | 2.1% |
| `model_a_cot_s43_in` | 68.3% [62.1%, 73.8%] | 85.4% | 96.9% | 41.2% | 63.7% | 100.0% | 95.0% | 91.7% | 51.7% | 35.0% | 0.0% |
| `model_a_cot_s43_xfer` | 65.8% [59.6%, 71.7%] | 82.9% | 96.2% | 38.8% | 58.8% | 100.0% | 91.7% | 91.7% | 45.0% | 35.0% | 0.0% |
| `model_a_cot_s44_in` | 67.9% [61.7%, 72.9%] | 84.2% | 96.8% | 41.2% | 62.5% | 100.0% | 91.7% | 95.0% | 50.0% | 35.0% | 0.0% |
| `model_a_cot_s44_xfer` | 64.6% [58.3%, 70.8%] | 82.9% | 96.4% | 31.2% | 63.7% | 98.8% | 88.3% | 85.0% | 51.7% | 33.3% | 0.4% |
| `model_b_cot_s42_in` | 68.8% [62.9%, 74.6%] | 85.4% | 96.9% | 43.8% | 63.7% | 98.8% | 96.7% | 93.3% | 51.7% | 33.3% | 0.4% |
| `model_b_cot_s42_xfer` | 67.5% [61.3%, 73.3%] | 82.9% | 95.8% | 38.8% | 63.7% | 100.0% | 95.0% | 88.3% | 51.7% | 35.0% | 0.0% |
| `model_b_cot_s43_in` | 66.2% [60.0%, 72.1%] | 82.9% | 95.8% | 38.8% | 63.7% | 96.2% | 93.3% | 91.7% | 48.3% | 31.7% | 0.8% |
| `model_b_cot_s43_xfer` | 64.2% [58.3%, 70.0%] | 82.5% | 96.2% | 28.7% | 63.7% | 100.0% | 91.7% | 80.0% | 50.0% | 35.0% | 0.0% |
| `model_b_cot_s44_in` | 67.9% [61.3%, 73.3%] | 83.8% | 96.3% | 41.2% | 63.7% | 98.8% | 95.0% | 93.3% | 50.0% | 33.3% | 0.4% |
| `model_b_cot_s44_xfer` | 64.6% [57.9%, 70.8%] | 82.1% | 96.5% | 32.5% | 61.3% | 100.0% | 95.0% | 80.0% | 48.3% | 35.0% | 0.0% |

## 2. 3-Seed CoT Mean ± SD Summary (`Seeds = 42, 43, 44`)

| Condition | Seeds | Overall | Operand Exact | `svhn_arith` | `visual_program` | `receipt_audit` | N=5 | OOD N=7 | OOD N=9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Model A-CoT (Interleaved) → Interleaved** | 3 | 68.3% ± 0.4% | 85.0% ± 0.7% | 41.7% ± 0.7% | 63.3% ± 0.7% | 100.0% ± 0.0% | 93.3% ± 1.7% | 51.1% ± 1.0% | 35.0% ± 0.0% |
| **Model A-CoT (Interleaved) → Batched Transfer** | 3 | 64.7% ± 1.0% | 81.9% ± 1.7% | 36.2% ± 4.3% | 61.7% ± 2.6% | 96.2% ± 5.4% | 87.8% ± 3.5% | 47.8% ± 3.5% | 33.9% ± 1.0% |
| **Model B-CoT (Batched) → Batched** | 3 | 67.6% ± 1.3% | 84.0% ± 1.3% | 41.2% ± 2.5% | 63.7% ± 0.0% | 97.9% ± 1.4% | 92.8% ± 1.0% | 50.0% ± 1.7% | 32.8% ± 1.0% |
| **Model B-CoT (Batched) → Interleaved Transfer** | 3 | 65.4% ± 1.8% | 82.5% ± 0.4% | 33.3% ± 5.1% | 62.9% ± 1.4% | 100.0% ± 0.0% | 82.8% ± 4.8% | 50.0% ± 1.7% | 35.0% ± 0.0% |

## 3. Stratified Exact Two-Sided Paired McNemar Tests

| Comparison | Stratum | Paired N | A-only | B-only | Exact p-value |
|---|---|---:|---:|---:|---:|
| `base3b_cot_interleaved_none` vs `base3b_cot_batched_none` | All 3 tasks | 240 | 65 | 14 | 5.195e-09 |
| `base3b_cot_interleaved_none` vs `base3b_cot_batched_none` | Inline operators (`svhn`+`prog`) | 160 | 20 | 6 | 0.009355 |
| `base3b_cot_interleaved_none` vs `base3b_cot_batched_none` | `receipt_audit` (post-gallery) | 80 | 45 | 8 | 2.368e-07 |
| `base3b_cot_interleaved_idx` vs `base3b_cot_batched_idx` | All 3 tasks | 240 | 27 | 17 | 0.1742 |
| `base3b_cot_interleaved_idx` vs `base3b_cot_batched_idx` | Inline operators (`svhn`+`prog`) | 160 | 15 | 9 | 0.3075 |
| `base3b_cot_interleaved_idx` vs `base3b_cot_batched_idx` | `receipt_audit` (post-gallery) | 80 | 12 | 8 | 0.5034 |
| `base7b_cot_interleaved_none` vs `base7b_cot_batched_none` | All 3 tasks | 240 | 48 | 27 | 0.0203 |
| `base7b_cot_interleaved_none` vs `base7b_cot_batched_none` | Inline operators (`svhn`+`prog`) | 160 | 26 | 27 | 1 |
| `base7b_cot_interleaved_none` vs `base7b_cot_batched_none` | `receipt_audit` (post-gallery) | 80 | 22 | 0 | 4.768e-07 |
| `base7b_cot_interleaved_idx` vs `base7b_cot_batched_idx` | All 3 tasks | 240 | 16 | 36 | 0.007787 |
| `base7b_cot_interleaved_idx` vs `base7b_cot_batched_idx` | Inline operators (`svhn`+`prog`) | 160 | 8 | 36 | 2.545e-05 |
| `base7b_cot_interleaved_idx` vs `base7b_cot_batched_idx` | `receipt_audit` (post-gallery) | 80 | 8 | 0 | 0.007812 |
| **3-Seed In-Layout (Final Answer)** | All 3 tasks | 720 | 13 | 8 | **0.3833** |
| **3-Seed In-Layout (Final Answer)** | `svhn_arith` | 240 | 8 | 7 | **1** |
| **3-Seed In-Layout (Final Answer)** | `visual_program` | 240 | 0 | 1 | **1** |
| **3-Seed In-Layout (Final Answer)** | Inline operators (`svhn`+`prog`) | 480 | 8 | 8 | **1** |
| **3-Seed In-Layout (Final Answer)** | `receipt_audit` (post-gallery) | 240 | 5 | 0 | **0.0625** |
| **3-Seed In-Layout (Final Answer)** | OOD `N in {7, 9}` (inline ops) | 240 | 2 | 1 | **1** |
| **3-Seed Transfer (Final Answer)** | All 3 tasks | 720 | 25 | 30 | **0.5901** |
| **3-Seed Transfer (Final Answer)** | `svhn_arith` | 240 | 23 | 16 | **0.3368** |
| **3-Seed Transfer (Final Answer)** | `visual_program` | 240 | 2 | 5 | **0.4531** |
| **3-Seed Transfer (Final Answer)** | Inline operators (`svhn`+`prog`) | 480 | 25 | 21 | **0.6587** |
| **3-Seed Transfer (Final Answer)** | `receipt_audit` (post-gallery) | 240 | 0 | 9 | **0.003906** |
| **3-Seed Transfer (Final Answer)** | OOD `N in {7, 9}` (inline ops) | 240 | 3 | 6 | **0.5078** |
| **3-Seed In-Layout (Operand Binding)** | All 3 tasks | 720 | 15 | 8 | **0.21** |
| **3-Seed In-Layout (Operand Binding)** | `svhn_arith` | 240 | 10 | 7 | **0.6291** |
| **3-Seed In-Layout (Operand Binding)** | `visual_program` | 240 | 0 | 1 | **1** |
| **3-Seed In-Layout (Operand Binding)** | Inline operators (`svhn`+`prog`) | 480 | 10 | 8 | **0.8145** |
| **3-Seed In-Layout (Operand Binding)** | `receipt_audit` (post-gallery) | 240 | 5 | 0 | **0.0625** |
| **3-Seed In-Layout (Operand Binding)** | OOD `N in {7, 9}` (inline ops) | 240 | 4 | 5 | **1** |
| **3-Seed Transfer (Operand Binding)** | All 3 tasks | 720 | 23 | 27 | **0.6718** |
| **3-Seed Transfer (Operand Binding)** | `svhn_arith` | 240 | 21 | 12 | **0.1628** |
| **3-Seed Transfer (Operand Binding)** | `visual_program` | 240 | 2 | 6 | **0.2891** |
| **3-Seed Transfer (Operand Binding)** | Inline operators (`svhn`+`prog`) | 480 | 23 | 18 | **0.5327** |
| **3-Seed Transfer (Operand Binding)** | `receipt_audit` (post-gallery) | 240 | 0 | 9 | **0.003906** |
| **3-Seed Transfer (Operand Binding)** | OOD `N in {7, 9}` (inline ops) | 240 | 19 | 9 | **0.08716** |
