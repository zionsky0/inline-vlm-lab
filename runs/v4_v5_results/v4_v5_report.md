# Studies 4 & 5 — Cross-Architecture (1D-RoPE vs 3D-MRoPE) & Real-World MUIRBENCH Report

## 1. Per-Job Summary

| Eval Job | Model | Samples | Overall Acc (95% CI) | Inline Topology Acc | Gallery Control Acc | Mean Layer Entropy |
|---|---|---:|---:|---:|---:|---:|
| `llava7b_cot_batched_idx` | `llava-hf/llava-interleave-qwen-7b-hf` | 240 | 4.6% [2.1%, 7.5%] | 3.1% (n=160) | 7.5% (n=80) | — |
| `llava7b_cot_interleaved_idx` | `llava-hf/llava-interleave-qwen-7b-hf` | 240 | 2.9% [0.8%, 5.0%] | 0.6% (n=160) | 7.5% (n=80) | — |
| `llava7b_muir_batched_idx` | `llava-hf/llava-interleave-qwen-7b-hf` | 240 | 35.0% [29.6%, 41.2%] | 37.9% (n=124) | 31.9% (n=116) | 0.8831 |
| `llava7b_muir_batched_none` | `llava-hf/llava-interleave-qwen-7b-hf` | 240 | 28.7% [22.9%, 34.6%] | 24.2% (n=124) | 33.6% (n=116) | — |
| `llava7b_muir_interleaved_idx` | `llava-hf/llava-interleave-qwen-7b-hf` | 240 | 37.1% [31.2%, 43.8%] | 38.7% (n=124) | 35.3% (n=116) | 0.8779 |
| `llava7b_muir_interleaved_none` | `llava-hf/llava-interleave-qwen-7b-hf` | 240 | 36.7% [30.0%, 42.9%] | 38.7% (n=124) | 34.5% (n=116) | — |
| `llava7b_s1_batched_idx` | `llava-hf/llava-interleave-qwen-7b-hf` | 190 | 16.8% [12.1%, 22.6%] | — | — | 0.8980 |
| `llava7b_s1_batched_none` | `llava-hf/llava-interleave-qwen-7b-hf` | 190 | 15.3% [10.5%, 20.5%] | — | — | — |
| `llava7b_s1_interleaved_idx` | `llava-hf/llava-interleave-qwen-7b-hf` | 190 | 11.1% [6.8%, 15.3%] | — | — | 0.8785 |
| `llava7b_s1_interleaved_none` | `llava-hf/llava-interleave-qwen-7b-hf` | 190 | 9.5% [5.8%, 13.7%] | — | — | — |
| `qwen3b_muir_batched_idx` | `Qwen/Qwen2.5-VL-3B-Instruct` | 240 | 39.2% [32.9%, 45.4%] | 44.4% (n=124) | 33.6% (n=116) | 0.8501 |
| `qwen3b_muir_batched_none` | `Qwen/Qwen2.5-VL-3B-Instruct` | 240 | 32.9% [27.1%, 38.8%] | 32.3% (n=124) | 33.6% (n=116) | — |
| `qwen3b_muir_interleaved_idx` | `Qwen/Qwen2.5-VL-3B-Instruct` | 240 | 42.9% [36.2%, 49.2%] | 48.4% (n=124) | 37.1% (n=116) | 0.8229 |
| `qwen3b_muir_interleaved_none` | `Qwen/Qwen2.5-VL-3B-Instruct` | 240 | 44.2% [37.5%, 50.4%] | 49.2% (n=124) | 38.8% (n=116) | — |
| `qwen7b_muir_batched_idx` | `Qwen/Qwen2.5-VL-7B-Instruct` | 240 | 45.4% [39.2%, 52.1%] | 48.4% (n=124) | 42.2% (n=116) | 0.7227 |
| `qwen7b_muir_batched_none` | `Qwen/Qwen2.5-VL-7B-Instruct` | 240 | 46.2% [40.0%, 52.5%] | 46.0% (n=124) | 46.6% (n=116) | — |
| `qwen7b_muir_interleaved_idx` | `Qwen/Qwen2.5-VL-7B-Instruct` | 240 | 48.3% [42.1%, 55.0%] | 53.2% (n=124) | 43.1% (n=116) | 0.7077 |
| `qwen7b_muir_interleaved_none` | `Qwen/Qwen2.5-VL-7B-Instruct` | 240 | 49.6% [43.3%, 55.8%] | 53.2% (n=124) | 45.7% (n=116) | — |
| `qwen7b_s1_batched_idx` | `Qwen/Qwen2.5-VL-7B-Instruct` | 190 | 48.4% [41.6%, 55.3%] | — | — | 0.8623 |
| `qwen7b_s1_batched_none` | `Qwen/Qwen2.5-VL-7B-Instruct` | 190 | 47.9% [41.6%, 55.3%] | — | — | — |
| `qwen7b_s1_interleaved_idx` | `Qwen/Qwen2.5-VL-7B-Instruct` | 190 | 51.6% [44.2%, 58.4%] | — | — | 0.8490 |
| `qwen7b_s1_interleaved_none` | `Qwen/Qwen2.5-VL-7B-Instruct` | 190 | 49.5% [42.6%, 56.8%] | — | — | — |
| `smolvlm2_cot_batched_idx` | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | 240 | 1.2% [0.0%, 2.9%] | 0.6% (n=160) | 2.5% (n=80) | — |
| `smolvlm2_cot_interleaved_idx` | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | 240 | 1.2% [0.0%, 2.9%] | 1.9% (n=160) | 0.0% (n=80) | — |
| `smolvlm2_muir_batched_idx` | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | 240 | 24.6% [19.2%, 29.6%] | 21.0% (n=124) | 28.4% (n=116) | 0.8371 |
| `smolvlm2_muir_batched_none` | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | 240 | 23.8% [18.3%, 29.6%] | 21.0% (n=124) | 26.7% (n=116) | — |
| `smolvlm2_muir_interleaved_idx` | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | 240 | 22.5% [17.5%, 27.9%] | 19.4% (n=124) | 25.9% (n=116) | 0.8039 |
| `smolvlm2_muir_interleaved_none` | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | 240 | 25.4% [20.0%, 31.7%] | 22.6% (n=124) | 28.4% (n=116) | — |
| `smolvlm2_s1_batched_idx` | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | 190 | 12.1% [7.9%, 16.8%] | — | — | 0.8598 |
| `smolvlm2_s1_batched_none` | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | 190 | 11.6% [7.4%, 16.3%] | — | — | — |
| `smolvlm2_s1_interleaved_idx` | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | 190 | 14.7% [10.0%, 19.5%] | — | — | 0.8110 |
| `smolvlm2_s1_interleaved_none` | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | 190 | 13.7% [8.9%, 18.4%] | — | — | — |

## 2. Paired McNemar Tests (Overall & Stratified by Real-World Prompt Topology)

| Prefix | Stratum | Paired N | Interleaved-Only | Batched-Only | Exact p-value |
|---|---|---:|---:|---:|---:|
| `llava7b_cot` (`idx`) | All samples | 240 | 4 | 8 | 0.3877 |
| `llava7b_cot` (`idx`) | Inline topology | 160 | 1 | 5 | 0.2188 |
| `llava7b_cot` (`idx`) | Contiguous gallery control | 80 | 3 | 3 | 1 |
| `llava7b_muir` (`idx`) | All samples | 240 | 17 | 12 | 0.4583 |
| `llava7b_muir` (`idx`) | Inline topology | 124 | 12 | 11 | 1 |
| `llava7b_muir` (`idx`) | Contiguous gallery control | 116 | 5 | 1 | 0.2188 |
| `llava7b_muir` (`none`) | All samples | 240 | 31 | 12 | 0.005402 |
| `llava7b_muir` (`none`) | Inline topology | 124 | 27 | 9 | 0.003933 |
| `llava7b_muir` (`none`) | Contiguous gallery control | 116 | 4 | 3 | 1 |
| `llava7b_s1` (`idx`) | All samples | 190 | 7 | 18 | 0.04329 |
| `llava7b_s1` (`none`) | All samples | 190 | 6 | 17 | 0.03469 |
| `qwen3b_muir` (`idx`) | All samples | 240 | 23 | 14 | 0.1877 |
| `qwen3b_muir` (`idx`) | Inline topology | 124 | 15 | 10 | 0.4244 |
| `qwen3b_muir` (`idx`) | Contiguous gallery control | 116 | 8 | 4 | 0.3877 |
| `qwen3b_muir` (`none`) | All samples | 240 | 41 | 14 | 0.0003553 |
| `qwen3b_muir` (`none`) | Inline topology | 124 | 30 | 9 | 0.001065 |
| `qwen3b_muir` (`none`) | Contiguous gallery control | 116 | 11 | 5 | 0.2101 |
| `qwen7b_muir` (`idx`) | All samples | 240 | 22 | 15 | 0.324 |
| `qwen7b_muir` (`idx`) | Inline topology | 124 | 18 | 12 | 0.3616 |
| `qwen7b_muir` (`idx`) | Contiguous gallery control | 116 | 4 | 3 | 1 |
| `qwen7b_muir` (`none`) | All samples | 240 | 25 | 17 | 0.28 |
| `qwen7b_muir` (`none`) | Inline topology | 124 | 18 | 9 | 0.1221 |
| `qwen7b_muir` (`none`) | Contiguous gallery control | 116 | 7 | 8 | 1 |
| `qwen7b_s1` (`idx`) | All samples | 190 | 11 | 5 | 0.2101 |
| `qwen7b_s1` (`none`) | All samples | 190 | 12 | 9 | 0.6636 |
| `smolvlm2_cot` (`idx`) | All samples | 240 | 3 | 3 | 1 |
| `smolvlm2_cot` (`idx`) | Inline topology | 160 | 3 | 1 | 0.625 |
| `smolvlm2_cot` (`idx`) | Contiguous gallery control | 80 | 0 | 2 | 0.5 |
| `smolvlm2_muir` (`idx`) | All samples | 240 | 19 | 24 | 0.5424 |
| `smolvlm2_muir` (`idx`) | Inline topology | 124 | 12 | 14 | 0.845 |
| `smolvlm2_muir` (`idx`) | Contiguous gallery control | 116 | 7 | 10 | 0.6291 |
| `smolvlm2_muir` (`none`) | All samples | 240 | 25 | 21 | 0.6587 |
| `smolvlm2_muir` (`none`) | Inline topology | 124 | 13 | 11 | 0.8388 |
| `smolvlm2_muir` (`none`) | Contiguous gallery control | 116 | 12 | 10 | 0.8318 |
| `smolvlm2_s1` (`idx`) | All samples | 190 | 16 | 11 | 0.4421 |
| `smolvlm2_s1` (`none`) | All samples | 190 | 16 | 12 | 0.5716 |
