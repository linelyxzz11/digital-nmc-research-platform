# Bank-Side DDR4 Linear Weights (QKV/O & FFN) Validation for SmolLM2-135M

This directory validates moving SmolLM2-135M's 30-layer linear weights (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) onto the **same bank-side DDR4-1600K x64 channel** used by KV Attention, under W8 and W4 quantization.

## 1. Real Ramulator 2.1 DDR4-1600K Weight Replay Results

All traces use the pinned Ramulator 2.1 binary (`/tmp/nmc-kv-bank.QpXsCp/replay`), pinned `NMC_kv_bank_validation_20261207/ddr4_config.json` (1× DDR4-1600K x64, 12.8 GB/s peak, 8 physical banks across 4 bank groups, FR-FCFS, open-page, all-bank refresh), and 4 KiB page-interleaved layout.

| Scheme | Operator | Bytes / Layer | 2-Shard w8 (GB/s, µs/L) | 2-Shard w32 (GB/s, µs/L) | 4-Shard w32 (GB/s, µs/L) | 30L DRAM-Only (2s w32) | Row-Hit Rate |
|---|---|---:|---:|---:|---:|---:|---:|
| **W8 per-ch** | QKV/O | 884,736 | 11.75 GB/s (`75.32 µs`) | 12.26 GB/s (`72.19 µs`) | 12.33 GB/s (`71.76 µs`) | **2.17 ms** | 98.8% |
| **W8 per-ch** | FFN | 2,654,208 | 12.09 GB/s (`219.49 µs`) | 12.31 GB/s (`215.65 µs`) | 12.33 GB/s (`215.22 µs`) | **6.47 ms** | 98.9% |
| **W4 asym-g64 / sym-g32** | QKV/O | 497,664 | 11.36 GB/s (`43.80 µs`) | 12.21 GB/s (`40.77 µs`) | 12.33 GB/s (`40.36 µs`) | **1.22 ms** | 98.9% |
| **W4 asym-g64 / sym-g32** | FFN | 1,492,992 | 11.97 GB/s (`124.69 µs`) | 12.30 GB/s (`121.42 µs`) | 12.34 GB/s (`121.02 µs`) | **3.64 ms** | 98.9% |
| **W4 sym-g64** | QKV/O | 470,016 | 11.29 GB/s (`41.64 µs`) | 12.26 GB/s (`38.32 µs`) | 12.40 GB/s (`37.91 µs`) | **1.15 ms** | 98.9% |
| **W4 sym-g64** | FFN | 1,410,048 | 11.93 GB/s (`118.20 µs`) | 12.30 GB/s (`114.66 µs`) | 12.34 GB/s (`114.25 µs`) | **3.44 ms** | 98.9% |
| **W4 sym-g128** | QKV/O | 457,728 | 11.26 GB/s (`40.67 µs`) | 12.25 GB/s (`37.36 µs`) | 12.39 GB/s (`36.95 µs`) | **1.12 ms** | 98.9% |
| **W4 sym-g128** | FFN | 1,371,648 | 11.94 GB/s (`114.89 µs`) | 12.29 GB/s (`111.65 µs`) | 12.33 GB/s (`111.25 µs`) | **3.35 ms** | 98.9% |

**Key DRAM finding**: Sequential bank-side linear weight streams achieve **12.25–12.40 GB/s (95.7%–96.9% of DDR4-1600K peak)** with **98.9% row-buffer hit rate** at `w=32`, delivering a **3.09×** DRAM-only linear speedup over the 4 GB/s centralized link (`8.64 ms` vs `26.60 ms` for W8; `4.86 ms` vs `14.96 ms` for W4-asym-g64).

---

## 2. Real 30-Layer SmolLM2-135M Weight Quantization Accuracy

Evaluated on the pinned checkpoint (`/tmp/smollm2-multilayer.KfKnRG`) across all 30 layers (`210` quantized linear projections) on 5 real prompts (`operations_log` 512 tok, `inventory_log` 512 tok, and 3 chat prompts; 1,094 evaluated tokens total).

| Scheme | 30L Linear (MiB) | Perplexity (FP32 = `2.4875`) | ΔPPL (%) | Top-1 Match | Mean Next-Token KL | Max KL | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **W8 per-ch** | 101.25 | **2.4917** | **+0.17%** | **5/5** | **0.0014** | 0.0040 | Virtually lossless |
| **W4 asym-g64** (FP16 scale+zp) | 56.95 | **2.5600** | **+2.91%** | **4/5** | **0.2446** | 0.6565 | **Best W4 Pareto point** |
| **W4 sym-g32** (FP16 scale) | 56.95 | 2.5612 | +2.96% | 3/5 | 0.4136 | 1.2050 | Higher KL than asym-g64 |
| **W4 sym-g64** (FP16 scale) | 53.79 | 2.6239 | +5.48% | 4/5 | 0.3706 | 0.8031 | Moderate degradation |
| **W4 sym-g128** (FP16 scale) | 52.34 | 2.6791 | +7.70% | 2/5 | 0.5673 | 0.9969 | Degraded |
| **W4 per-ch** (FP16 scale) | 50.90 | 2.8869 | +16.06% | 2/5 | 0.9861 | 2.0328 | Unacceptable |
| Mixed W8-QKV/O + W4-asym-g64 FFN | 68.03 | 2.6004 | +4.54% | 4/5 | 0.1978 | 0.3857 | Lowest max-KL among W4 |

---

## 3. Exact 256 MiB DRAM Footprint Check (4K & 8K Context)

Includes exact 30-layer linear weights + KV cache (`FP16 = 768 B/tok`, `INT8 = 396 B/tok` including `+12 B/tok` per-head FP16 scales) and `lm_head` (`27.00 MiB` W8).

| Weight Scheme | 30L Linear | + 4K FP16 KV (`90 MiB`) | + 4K FP16 KV + `lm_head` | + 8K FP16 KV (`180 MiB`) | + 8K INT8 KV (`92.81 MiB`) |
|---|---:|---:|---:|---:|---:|
| **W8 per-ch** | 101.25 MiB | **191.25 MiB** (PASS) | **218.25 MiB** (PASS) | 281.25 MiB (**EXCEEDS 256 MiB**) | **194.06 MiB** (PASS) |
| **W4 asym-g64** | 56.95 MiB | **146.95 MiB** (PASS) | **173.95 MiB** (PASS) | **236.95 MiB** (PASS) | **149.77 MiB** (PASS) |
| **W4 sym-g64** | 53.79 MiB | **143.79 MiB** (PASS) | **170.79 MiB** (PASS) | **233.79 MiB** (PASS) | **146.60 MiB** (PASS) |

> **Capacity takeaway**: At 4K, both W8 and W4 fit in 256 MiB DRAM even with `lm_head`. At **8K**, W8 + FP16 KV (`281.25 MiB`) exceeds 256 MiB, so **8K requires either W4 weights (`236.95 MiB`) or INT8 KV (`194.06 MiB`)**!

---

## 4. Fair Apples-to-Apples 30-Layer End-to-End Decode Latency at 4K

NMC realistic total adds the verified ping-pong exposed non-weight linear overhead (`3.514 ms/30L` from `NMC_ffn_stream_20261207`) to the Ramulator-measured bank-side DRAM drain (`2-shard w32`) plus verified 4K FP16 NMC Attention (`7.621 ms`).

| Weight Scheme (with FP16 KV Attn) | NMC Linear (DRAM + non-weight) | NMC 4K 30L Block (DRAM floor) | Central Same-Prec 4K Block | **Speedup vs Same-Prec Central** | **Speedup vs W8/FP16 Central (`48.26 ms`)** |
|---|---:|---:|---:|---:|---:|
| **W8 per-ch** (lossless, `+0.17%` PPL) | `8.64 + 3.51 = 12.15 ms` | **19.77 ms** (`16.26 ms`) | 48.26 ms | **2.44×** | **2.44×** |
| **W4 asym-g64** (`+2.91%` PPL, `4/5` top-1) | `4.86 + 3.51 = 8.37 ms` | **16.00 ms** (`12.49 ms`) | 36.62 ms | **2.29×** | **3.02×** |
| **W4 sym-g64** (`+5.48%` PPL, `4/5` top-1) | `4.59 + 3.51 = 8.10 ms` | **15.72 ms** (`12.21 ms`) | 35.79 ms | **2.27×** | **3.07×** |

*(Combining bank-side **W4 asym-g64** linear weights with **INT8 KV + opt Root** attention (`~3.32 ms`) pushes the 4K 30L Transformer block down to **`11.70 ms`** — **`4.13×`** vs W8/FP16 centralized and **`2.12×`** vs an equivalently quantized W4/INT8-KV 4 GB/s centralized baseline at `24.82 ms`!)*

## Reproduction
```sh
python3 replay_linear.py
/tmp/smollm2-multilayer.KfKnRG/venv/bin/python eval_weight_quant.py
python3 summarize_bank_side.py
```
Artifacts: [`ramulator_linear_results.json`](ramulator_linear_results.json), [`weight_quant_accuracy.json`](weight_quant_accuracy.json), [`results.json`](results.json).
