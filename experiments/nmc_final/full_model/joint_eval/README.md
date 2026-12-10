# Joint 30-Layer SmolLM2-135M Accuracy & Non-Weight Linear Overhead Study

This directory evaluates the **joint accuracy** of combining quantized linear weights (`W8` / `W4 asym-g64`) with quantized KV cache (`FP16` / `INT8` / `Mixed K8V4` / `KIVI INT4`) across all 30 layers of `SmolLM2-135M-Instruct` (`/tmp/smollm2-multilayer.KfKnRG`), and audits `NMC_ffn_stream_20261207/results/combined_timing.csv` to quantify how much of the `3.514 ms` exposed non-weight linear overhead can be eliminated.

## 1. Key Discovery: `down_proj` & `QKV/O` Input Reuse Cuts Non-Weight Overhead by 77.6% (`3.514 ms → 0.788 ms`)

Inspecting `NMC_ffn_stream_20261207/results/combined_timing.csv` phase-by-phase reveals:
- **Phases 0–15 (`gate_proj` + `up_proj`)** already reuse the 576-byte input vector (loaded once in Phase 0 for `1,711` cycles; `0` cycles in Phases 1–15), and every band's compute+readback (`1,757` cyc) is 100% hidden behind weight prefetch.
- **Phases 16–24 (`down_proj`, 9 bands)** reload the **exact same 1,536-byte SwiGLU activation vector on every single band** (`4,531` cycles × 9 = `40,779` cycles), exposing **`8 × 4,531 = 36,248` redundant cycles/layer (`2.175 ms` across 30L)** on the critical path (82.5% of FFN's `43,927` exposed non-weight cycles)!
- Extending the already-verified input-reuse mechanism (`NMC_ffn_rtl_20261207/share/`) to `down_proj` (192 B/Worker < 5,120 B Worker scratch) and `QKV/O` (Q/K/V share one 576 B input; O shares one 576 B input) reduces exposed non-weight linear overhead from **`3.514 ms` → `0.788 ms` (`-2.726 ms` saved across 30L)**:
  - FFN exposed non-weight: `43,927 → 7,679` cyc/L (`2.636 → 0.461 ms`)
  - QKV/O exposed non-weight: `14,642 → 5,460` cyc/L (`0.879 → 0.328 ms`)
- **Ping-pong overlap verification**: Under bank-side DDR4-1600K (`12.30 GB/s`), even the smallest W4 asym-g64 band takes `2,529` cyc (`gate/up`) and `2,248` cyc (`down`), both strictly exceeding max band compute+readback (`1,757` and `1,118` cyc) — so **100% of band compute+readback stays hidden behind DRAM weight prefetch**.

---

## 2. Real Joint 30-Layer Accuracy & Stacked 4K End-to-End Pareto Frontier

Evaluated on `SmolLM2-135M-Instruct` across all 30 layers (210 quantized linear projections + patched SDPA quantized KV cache) on 5 prompts (`operations_512`, `inventory_512`, 3 chat prompts; FP32+FP16 KV reference PPL = `2.8984`) plus **16-step greedy decode** on `operations_512` and `inventory_512`.

| Operating Point (30L Weights + KV) | NMC 4K 30L Block (Linear + Attn) | vs W8/FP16 Central (`48.26 ms`) | **Fair vs Same-Prec Central** | PPL (`ΔPPL%`) | Top-1 | Mean KL | 16-Tok Greedy (`ops` / `inv`) | 8K DRAM (`≤256 MiB`?) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`w8_fp16_kv`** | **16.62 ms** (`9.43 + 7.19`) | **2.90×** | **2.90×** | `2.9021` (`+0.13%`) | **5/5** | `0.00285` | **16/16** / **16/16** | `281.25 MiB` (No) |
| **`w8_int8_kv`** *(Lossless Sweet Spot)* | **12.86 ms** (`9.43 + 3.44`) | **3.75×** | **2.86×** | **`2.8997` (`+0.04%`)** | **5/5** | **`0.00494`** | **16/16** / **16/16** | **`194.06 MiB` (YES)** |
| **`w8_kivi_int4_kv`** *(Near-Lossless Best)* | **11.17 ms** (`9.43 + 1.75`) | **4.31×** | **2.83×** | **`2.9410` (`+1.47%`)** | **5/5** | **`0.04632`** | **16/16** / **16/16** | **`154.69 MiB` (YES)** |
| `w4asym64_int8_kv` *(RTN W4)* | **9.09 ms** (`5.65 + 3.44`) | **5.30×** | **2.77×** | `3.0206` (`+4.22%`) | 4/5 | `0.30417` | 1/16 / 1/16 | `149.76 MiB` (YES) |
| `w4asym64_mixed_k8v4_kv` *(RTN W4)* | **8.32 ms** (`5.65 + 2.67`) | **5.79×** | **2.74×** | `3.0326` (`+4.63%`) | 4/5 | `0.31877` | 1/16 / 1/16 | `131.95 MiB` (YES) |
| `w4asym64_kivi_int4_kv` *(RTN W4)* | **7.40 ms** (`5.65 + 1.75`) | **6.51×** | **2.70×** | `3.0512` (`+5.27%`) | 4/5 | `0.33613` | 16/16 / 1/16 | `110.39 MiB` (YES) |

### Key Conclusions
1. **`W8` bank-side weights + `INT8` or `KIVI INT4` KV is the clear production Pareto winner**: It delivers **`3.75×`–`4.31×`** end-to-end 4K speedup (**`2.83×`–`2.86×` fair** vs equivalently quantized centralized baselines), **zero greedy divergence (`16/16` on both prompts)**, **5/5 top-1 match**, `+0.04%`–`+1.47%` PPL, and fits comfortably inside the **256 MiB DRAM budget at both 4K and 8K**.
2. **Uncalibrated RTN `W4` degrades greedy generation on a 135M model**: While `W4 asym-g64 + KIVI INT4 KV` reaches **`7.40 ms` (`6.51×`)**, RTN W4 causes `+4.2%–5.3%` PPL drift and breaks greedy decode at token 2. Reaching the `7.4–9.1 ms` W4 tier without quality loss requires calibrated W4 quantization (AWQ/GPTQ/QAT), which has the exact same DRAM byte layout and timing measured here.

## Reproduction
```sh
/tmp/smollm2-multilayer.KfKnRG/venv/bin/python eval_joint.py
python3 analyze_linear_overhead.py
python3 build_joint_summary.py
```
Artifacts: [`joint_accuracy.json`](joint_accuracy.json), [`linear_overhead_analysis.json`](linear_overhead_analysis.json), [`results.json`](results.json).
