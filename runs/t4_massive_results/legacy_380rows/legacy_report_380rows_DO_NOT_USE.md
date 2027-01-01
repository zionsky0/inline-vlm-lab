> [!CAUTION]
> **Do not cite these numbers.** This report was auto-generated on 2026-12-14 by pooling all 380 rows
> per run: 190 original-order problems plus 190 shuffled copies (`permutation_seed = 101`) whose answer
> keys were never recomputed after the images were re-ordered. The shuffled half is graded against wrong
> answers. Valid Study 1 numbers use only the 190 original-order rows: see
> [`../clean_study1_report.md`](../clean_study1_report.md), [`../README.md`](../README.md), and
> [`../../audit/REVIEWER_CHECKS.md`](../../audit/REVIEWER_CHECKS.md).
# inline-vlm-lab Experiment Report (`t4_massive_results`)

## 1. Overall Results (Accuracy, 95% Bootstrap CI, Attribute-Swap Rate & Entropy)

| Eval Job | Samples | Accuracy (95% CI) | Swap Rate | Mean Entropy |
|---|---:|---:|---:|---:|
| `base_batched_idx` | 380 | 27.1% [22.9%, 31.6%] | 12.4% | 0.8550 |
| `base_batched_none` | 380 | 20.0% [16.3%, 24.2%] | 11.3% | 0.8537 |
| `base_interleaved_idx` | 380 | 35.0% [30.3%, 40.3%] | 18.4% | 0.8232 |
| `base_interleaved_none` | 380 | 33.9% [29.2%, 38.9%] | 18.7% | 0.8217 |
| `model_a_on_interleaved_idx` | 380 | 45.3% [40.3%, 50.5%] | 15.0% | 0.8235 |
| `model_a_on_interleaved_none` | 380 | 43.2% [38.2%, 48.4%] | 15.8% | 0.8201 |
| `model_a_transfer_batched_idx` | 380 | 46.1% [40.8%, 51.1%] | 13.4% | 0.8563 |
| `model_b_on_batched_idx` | 380 | 41.3% [36.3%, 46.3%] | 13.9% | 0.8334 |
| `model_b_transfer_interleaved_idx` | 380 | 38.9% [33.9%, 44.2%] | 15.8% | 0.7994 |
| `model_c_on_interleaved_idx` | 380 | 43.7% [38.7%, 48.9%] | 15.8% | 0.8191 |
| `model_c_on_interleaved_none` | 380 | 42.4% [37.4%, 47.1%] | 16.6% | 0.8222 |

## 2. Scaling Cliff (Accuracy % by Image Count $N$)

| Eval Job | N=2 | N=4 | N=6 | N=8 | N=10 |
|---|---:|---:|---:|---:|---:|
| `base_batched_idx` | 45.0% | 37.5% | 25.0% | 18.8% | 13.8% |
| `base_batched_none` | 40.0% | 22.5% | 17.5% | 11.2% | 13.8% |
| `base_interleaved_idx` | 51.7% | 40.0% | 35.0% | 22.5% | 30.0% |
| `base_interleaved_none` | 55.0% | 35.0% | 32.5% | 25.0% | 27.5% |
| `model_a_on_interleaved_idx` | 71.7% | 41.2% | 37.5% | 38.8% | 43.8% |
| `model_a_on_interleaved_none` | 71.7% | 38.8% | 38.8% | 35.0% | 38.8% |
| `model_a_transfer_batched_idx` | 70.0% | 43.8% | 41.2% | 37.5% | 43.8% |
| `model_b_on_batched_idx` | 53.3% | 40.0% | 42.5% | 38.8% | 35.0% |
| `model_b_transfer_interleaved_idx` | 48.3% | 45.0% | 36.2% | 32.5% | 35.0% |
| `model_c_on_interleaved_idx` | 70.0% | 42.5% | 38.8% | 36.2% | 37.5% |
| `model_c_on_interleaved_none` | 70.0% | 38.8% | 37.5% | 35.0% | 37.5% |

## 3. Accuracy & Swap Rate by Task Type

| Eval Job | arith_chain | attr_swap | key_value_lookup | visual_diff |
|---|---:|---:|---:|---:|
| `base_batched_idx` | 12.0% (sw 7%) | 66.0% (sw 32%) | 27.5% (sw 10%) | 3.0% (sw 0%) |
| `base_batched_none` | 11.0% (sw 5%) | 59.0% (sw 38%) | 5.0% (sw 0%) | 2.0% (sw 0%) |
| `base_interleaved_idx` | 15.0% (sw 8%) | 65.0% (sw 34%) | 61.3% (sw 35%) | 4.0% (sw 0%) |
| `base_interleaved_none` | 16.0% (sw 6%) | 65.0% (sw 34%) | 55.0% (sw 39%) | 4.0% (sw 0%) |
| `model_a_on_interleaved_idx` | 23.0% (sw 4%) | 66.0% (sw 34%) | 76.2% (sw 24%) | 22.0% (sw 0%) |
| `model_a_on_interleaved_none` | 21.0% (sw 2%) | 66.0% (sw 34%) | 70.0% (sw 30%) | 21.0% (sw 0%) |
| `model_a_transfer_batched_idx` | 21.0% (sw 4%) | 66.0% (sw 34%) | 83.8% (sw 16%) | 21.0% (sw 0%) |
| `model_b_on_batched_idx` | 10.0% (sw 1%) | 66.0% (sw 34%) | 77.5% (sw 22%) | 19.0% (sw 0%) |
| `model_b_transfer_interleaved_idx` | 11.0% (sw 1%) | 66.0% (sw 34%) | 68.8% (sw 31%) | 16.0% (sw 0%) |
| `model_c_on_interleaved_idx` | 22.0% (sw 2%) | 66.0% (sw 34%) | 70.0% (sw 30%) | 22.0% (sw 0%) |
| `model_c_on_interleaved_none` | 22.0% (sw 3%) | 66.0% (sw 34%) | 67.5% (sw 32%) | 19.0% (sw 0%) |

## 4. Paired Statistical Tests (Exact Two-Sided McNemar)

| Comparison | Paired N | A-only Correct | B-only Correct | p-value |
|---|---:|---:|---:|---:|
| `model_a_on_interleaved_idx` vs `model_b_on_batched_idx` | 380 | 28 | 13 | 0.02753 |
| `model_c_on_interleaved_none` vs `model_b_on_batched_idx` | 380 | 21 | 17 | 0.6271 |
| `model_a_on_interleaved_idx` vs `model_c_on_interleaved_idx` | 380 | 13 | 7 | 0.2632 |
| `model_a_transfer_batched_idx` vs `model_b_transfer_interleaved_idx` | 380 | 36 | 9 | 6.575e-05 |
| `base_interleaved_idx` vs `base_batched_idx` | 380 | 37 | 7 | 5.3e-06 |
| `base_interleaved_none` vs `base_batched_none` | 380 | 61 | 8 | 3.243e-11 |
| `model_a_on_interleaved_idx` vs `base_interleaved_idx` | 380 | 49 | 10 | 2.706e-07 |
| `model_b_on_batched_idx` vs `base_batched_idx` | 380 | 66 | 12 | 3.486e-10 |

## 5. Generated Figures

- `fig1_scaling_cliff.png`
- `fig2_layer_entropy.png`
