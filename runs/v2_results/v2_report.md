# Study 2 (v2) — Multi-Seed No-Ceiling & 7B Cross-Scale Report

## 1. Per-Job Results (`N = 240` Counterbalanced Clean Samples Each)

| Eval Job | Accuracy (95% CI) | `svhn_arith` | `receipt_audit` | `visual_program` | N=3 | N=5 | OOD N=7 | OOD N=9 | Swap Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base3b_batched_idx` | 0.8% [0.0%, 2.1%] | 1.2% | 1.2% | 0.0% | 1.7% | 0.0% | 1.7% | 0.0% | 6.2% |
| `base3b_batched_none` | 0.8% [0.0%, 2.1%] | 1.2% | 1.2% | 0.0% | 1.7% | 1.7% | 0.0% | 0.0% | 8.8% |
| `base3b_interleaved_idx` | 2.9% [0.8%, 5.4%] | 2.5% | 2.5% | 3.8% | 6.7% | 0.0% | 5.0% | 0.0% | 8.8% |
| `base3b_interleaved_none` | 2.5% [0.8%, 4.6%] | 1.2% | 2.5% | 3.8% | 6.7% | 0.0% | 3.3% | 0.0% | 9.2% |
| `base7b_batched_idx` | 4.2% [2.1%, 6.7%] | 3.8% | 3.8% | 5.0% | 11.7% | 1.7% | 1.7% | 1.7% | 8.8% |
| `base7b_batched_none` | 5.8% [3.3%, 9.2%] | 6.2% | 6.2% | 5.0% | 11.7% | 3.3% | 3.3% | 5.0% | 8.3% |
| `base7b_interleaved_idx` | 3.3% [1.2%, 5.8%] | 1.2% | 6.2% | 2.5% | 6.7% | 0.0% | 3.3% | 3.3% | 9.6% |
| `base7b_interleaved_none` | 3.8% [1.7%, 6.2%] | 0.0% | 7.5% | 3.8% | 8.3% | 0.0% | 3.3% | 3.3% | 7.9% |
| `model_a_s42_in` | 9.6% [6.2%, 13.3%] | 7.5% | 3.8% | 17.5% | 30.0% | 3.3% | 5.0% | 0.0% | 9.6% |
| `model_a_s42_xfer` | 5.8% [3.3%, 9.2%] | 1.2% | 3.8% | 12.5% | 16.7% | 3.3% | 1.7% | 1.7% | 9.2% |
| `model_a_s43_in` | 10.4% [6.7%, 15.0%] | 6.2% | 5.0% | 20.0% | 33.3% | 0.0% | 6.7% | 1.7% | 7.5% |
| `model_a_s43_xfer` | 7.1% [4.2%, 10.8%] | 2.5% | 3.8% | 15.0% | 21.7% | 0.0% | 5.0% | 1.7% | 7.1% |
| `model_a_s44_in` | 9.2% [5.8%, 12.9%] | 6.2% | 3.8% | 17.5% | 28.3% | 1.7% | 6.7% | 0.0% | 9.2% |
| `model_a_s44_xfer` | 8.3% [5.0%, 12.5%] | 0.0% | 5.0% | 20.0% | 25.0% | 1.7% | 6.7% | 0.0% | 9.6% |
| `model_b_s42_in` | 6.7% [3.8%, 10.0%] | 1.2% | 2.5% | 16.2% | 21.7% | 1.7% | 3.3% | 0.0% | 11.7% |
| `model_b_s42_xfer` | 5.0% [2.5%, 7.9%] | 0.0% | 3.8% | 11.2% | 15.0% | 0.0% | 3.3% | 1.7% | 10.8% |
| `model_b_s43_in` | 7.1% [4.2%, 10.4%] | 2.5% | 6.2% | 12.5% | 21.7% | 3.3% | 3.3% | 0.0% | 8.3% |
| `model_b_s43_xfer` | 6.2% [3.3%, 9.2%] | 1.2% | 7.5% | 10.0% | 18.3% | 1.7% | 3.3% | 1.7% | 10.0% |
| `model_b_s44_in` | 10.8% [7.1%, 15.0%] | 5.0% | 7.5% | 20.0% | 31.7% | 5.0% | 6.7% | 0.0% | 10.4% |
| `model_b_s44_xfer` | 9.6% [6.2%, 13.8%] | 3.8% | 7.5% | 17.5% | 28.3% | 1.7% | 6.7% | 1.7% | 9.2% |

## 2. Multi-Seed Mean ± SD Summary (`Seeds = 42, 43, 44`)

| Condition | Seeds | Overall (Mean ± SD) | `svhn_arith` | `receipt_audit` | `visual_program` | OOD N=9 |
|---|---:|---:|---:|---:|---:|---:|
| **Model A (Interleaved) → Interleaved** | 3 | 9.7% ± 0.6% | 6.7% ± 0.7% | 4.2% ± 0.7% | 18.3% ± 1.4% | 0.6% ± 1.0% |
| **Model A (Interleaved) → Batched Transfer** | 3 | 7.1% ± 1.2% | 1.2% ± 1.2% | 4.2% ± 0.7% | 15.8% ± 3.8% | 1.1% ± 1.0% |
| **Model B (Batched) → Batched** | 3 | 8.2% ± 2.3% | 2.9% ± 1.9% | 5.4% ± 2.6% | 16.2% ± 3.8% | 0.0% ± 0.0% |
| **Model B (Batched) → Interleaved Transfer** | 3 | 6.9% ± 2.4% | 1.7% ± 1.9% | 6.2% ± 2.2% | 12.9% ± 4.0% | 1.7% ± 0.0% |

## 3. Exact Two-Sided Paired McNemar Tests

| Comparison | Paired N | A-only | B-only | Exact p-value |
|---|---:|---:|---:|---:|
| `base3b_interleaved_none` vs `base3b_batched_none` | 240 | 6 | 2 | 0.2891 |
| `base3b_interleaved_idx` vs `base3b_batched_idx` | 240 | 6 | 1 | 0.125 |
| `base7b_interleaved_none` vs `base7b_batched_none` | 240 | 6 | 11 | 0.3323 |
| `base7b_interleaved_idx` vs `base7b_batched_idx` | 240 | 3 | 5 | 0.7266 |
| **Pooled 3-Seed In-Layout (`Model A` vs `Model B`)** | 720 | 33 | 22 | **0.177** |
| **Pooled 3-Seed Cross-Transfer (`A→Batched` vs `B→Interleaved`)** | 720 | 24 | 23 | **1** |
| **Pooled 3-Seed Both on Batched (`A→Batched` vs `B→Batched`)** | 720 | 23 | 31 | **0.3409** |
