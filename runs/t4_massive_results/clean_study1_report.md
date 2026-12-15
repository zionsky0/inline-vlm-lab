# Study 1 — Clean Unpermuted Split & 36-Layer Mechanistic Report (`N=190` / job)

## 1. Clean Accuracy & Attention Entropy (`permutation_seed=None`)

| Eval Job | Accuracy (95% CI) | `arith_chain` | `attr_swap` | `key_value` | `visual_diff` | OOD N=8 | OOD N=10 | Mean Entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_batched_idx` | 37.9% [31.1%, 45.3%] | 14.0% | 98.0% | 35.0% | 4.0% | 32.5% | 25.0% | 0.8555 |
| `base_batched_none` | 27.4% [21.1%, 34.2%] | 12.0% | 84.0% | 7.5% | 2.0% | 17.5% | 25.0% | 0.8545 |
| `base_interleaved_idx` | 47.9% [40.5%, 54.7%] | 16.0% | 98.0% | 80.0% | 4.0% | 37.5% | 47.5% | 0.8237 |
| `base_interleaved_none` | 47.4% [40.5%, 54.2%] | 16.0% | 98.0% | 77.5% | 4.0% | 40.0% | 45.0% | 0.8222 |
| `model_a_on_interleaved_idx` | 59.5% [53.2%, 66.3%] | 24.0% | 100.0% | 100.0% | 22.0% | 57.5% | 57.5% | 0.8230 |
| `model_a_on_interleaved_none` | 58.9% [52.1%, 65.8%] | 24.0% | 100.0% | 100.0% | 20.0% | 55.0% | 55.0% | 0.8199 |
| `model_a_transfer_batched_idx` | 57.4% [50.5%, 63.7%] | 22.0% | 100.0% | 92.5% | 22.0% | 50.0% | 57.5% | 0.8568 |
| `model_b_on_batched_idx` | 55.8% [48.9%, 63.2%] | 12.0% | 100.0% | 100.0% | 20.0% | 55.0% | 52.5% | 0.8330 |
| `model_b_transfer_interleaved_idx` | 53.2% [46.3%, 60.5%] | 10.0% | 100.0% | 92.5% | 18.0% | 50.0% | 55.0% | 0.8000 |
| `model_c_on_interleaved_idx` | 58.9% [52.6%, 66.3%] | 22.0% | 100.0% | 100.0% | 22.0% | 57.5% | 55.0% | 0.8188 |
| `model_c_on_interleaved_none` | 57.9% [51.1%, 64.7%] | 22.0% | 100.0% | 100.0% | 18.0% | 57.5% | 55.0% | 0.8217 |

## 2. Mechanistic Findings Across 36 Decoder Layers

### Top 8 Binding Layers (Largest Entropy Drop: `base_batched_idx` − `base_interleaved_idx`)

| Layer | Base Batched Entropy | Base Interleaved Entropy | Δ Entropy (Batched − Interleaved) |
|---:|---:|---:|---:|
| Layer 1 | 0.8432 | 0.7200 | **+0.1232** |
| Layer 20 | 0.8564 | 0.7515 | **+0.1049** |
| Layer 14 | 0.8448 | 0.7537 | **+0.0911** |
| Layer 15 | 0.8624 | 0.7827 | **+0.0797** |
| Layer 2 | 0.8721 | 0.7982 | **+0.0739** |
| Layer 17 | 0.8879 | 0.8229 | **+0.0649** |
| Layer 0 | 0.7380 | 0.6745 | **+0.0635** |
| Layer 13 | 0.7915 | 0.7427 | **+0.0489** |

### Mid-to-Late Layer (18–31) Entropy by Prediction Outcome

| Eval Job | Correct Predictions | Wrong Predictions | Attribute-Swap Errors |
|---|---:|---:|---:|
| `base_batched_idx` | 0.8487 (n=72) | 0.8735 (n=118) | 0.8735 (n=7) |
| `base_batched_none` | 0.8689 (n=52) | 0.8620 (n=138) | 0.8823 (n=9) |
| `base_interleaved_idx` | 0.8236 (n=91) | 0.8473 (n=99) | 0.8422 (n=10) |
| `base_interleaved_none` | 0.8265 (n=90) | 0.8363 (n=100) | 0.8405 (n=11) |
| `model_a_on_interleaved_idx` | 0.8172 (n=113) | 0.8441 (n=77) | 0.8566 (n=1) |
| `model_a_on_interleaved_none` | 0.8103 (n=112) | 0.8289 (n=78) | 0.8204 (n=1) |
| `model_a_transfer_batched_idx` | 0.8483 (n=109) | 0.8798 (n=81) | 0.8806 (n=5) |
| `model_b_on_batched_idx` | 0.8072 (n=106) | 0.8496 (n=84) | — (n=0) |
| `model_b_transfer_interleaved_idx` | 0.7953 (n=101) | 0.8326 (n=89) | 0.8255 (n=4) |
| `model_c_on_interleaved_idx` | 0.8093 (n=112) | 0.8432 (n=78) | 0.8652 (n=1) |
| `model_c_on_interleaved_none` | 0.8164 (n=110) | 0.8311 (n=80) | 0.8388 (n=1) |

## 3. Clean Paired McNemar Tests (Overall N=190 & Non-Saturated Compositional Subset N=100)

| Comparison | Subset | Paired N | A-only | B-only | Exact p-value |
|---|---|---:|---:|---:|---:|
| `base_interleaved_none` vs `base_batched_none` | All 4 tasks | 190 | 41 | 3 | 1.618e-09 |
| `base_interleaved_none` vs `base_batched_none` | Compositional (`arith` + `diff`) | 100 | 6 | 3 | 0.5078 |
| `base_interleaved_none` vs `base_batched_none` | `arith_chain` only | 50 | 5 | 3 | 0.7266 |
| `base_interleaved_idx` vs `base_batched_idx` | All 4 tasks | 190 | 22 | 3 | 0.0001565 |
| `base_interleaved_idx` vs `base_batched_idx` | Compositional (`arith` + `diff`) | 100 | 2 | 1 | 1 |
| `base_interleaved_idx` vs `base_batched_idx` | `arith_chain` only | 50 | 2 | 1 | 1 |
| `model_a_on_interleaved_idx` vs `model_b_on_batched_idx` | All 4 tasks | 190 | 11 | 4 | 0.1185 |
| `model_a_on_interleaved_idx` vs `model_b_on_batched_idx` | Compositional (`arith` + `diff`) | 100 | 11 | 4 | 0.1185 |
| `model_a_on_interleaved_idx` vs `model_b_on_batched_idx` | `arith_chain` only | 50 | 7 | 1 | 0.07031 |
| `model_a_transfer_batched_idx` vs `model_b_transfer_interleaved_idx` | All 4 tasks | 190 | 11 | 3 | 0.05737 |
| `model_a_transfer_batched_idx` vs `model_b_transfer_interleaved_idx` | Compositional (`arith` + `diff`) | 100 | 10 | 2 | 0.03857 |
| `model_a_transfer_batched_idx` vs `model_b_transfer_interleaved_idx` | `arith_chain` only | 50 | 8 | 2 | 0.1094 |
| `model_c_on_interleaved_none` vs `model_b_on_batched_idx` | All 4 tasks | 190 | 8 | 4 | 0.3877 |
| `model_c_on_interleaved_none` vs `model_b_on_batched_idx` | Compositional (`arith` + `diff`) | 100 | 8 | 4 | 0.3877 |
| `model_c_on_interleaved_none` vs `model_b_on_batched_idx` | `arith_chain` only | 50 | 6 | 1 | 0.125 |
