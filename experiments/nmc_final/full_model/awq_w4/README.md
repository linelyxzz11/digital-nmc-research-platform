# Zero-Leakage AWQ W4 + Mixed-Precision Quantization for SmolLM2-135M

This experiment tests whether **zero-leakage AWQ (activation-aware per-channel scaling + MSE weight clipping)** and mixed-precision W8/W4 restore accuracy and greedy generation fidelity in the `<10 ms` (`>5×` E2E) W4 weight tier on `SmolLM2-135M-Instruct` (`/tmp/smollm2-multilayer.KfKnRG`).

## 1. Zero-Leakage Calibration Protocol

- **Calibration set**: 4 independent prose & Python code paragraphs (`285` tokens total, hardcoded in `eval_awq_w4.py`) with **zero overlap** with the evaluation prompts (`operations_512`, `inventory_512`, and 3 chat prompts).
- **Method**: For each of the 210 linear projections across all 30 layers, grid-search `alpha ∈ {0.0, 0.25, 0.5, 0.75, 1.0}` (`s_j = mean(|x_j|)^alpha`) and clipping ratio `clip ∈ {1.0, 0.95, 0.90}` minimizing calibration output MSE `||x W^T - (x/s) Q(W s)^T||_2^2`. Per-channel scale `s` folds into RMSNorm/upstream weights at **zero runtime DRAM byte overhead**.

## 2. Joint 30-Layer Results (AWQ W4 + Stacked Verilator-Verified KV Attention)

Combining our Ramulator-validated bank-side linear weights + `0.788 ms` exposed non-weight overhead (with `down_proj`/QKV input reuse) with the Verilator-verified Phase 3 stacked KV attention (`INT8 = 111.70 µs/L = 3.35 ms/30L` [#22]; `KIVI-INT4 = 55.74 µs/L = 1.67 ms/30L` [#21]):

| Configuration (30L Weights + KV) | 4K 30L Block (ms) | vs W8/FP16 Central (`48.26 ms`) | **Fair vs Same-Prec Central** | PPL (Ref `2.8984`) | ΔPPL (%) | Top-1 | Mean KL | 16-Tok Greedy (`ops` / `inv`) | 8K DRAM (`≤256 MiB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *RTN W4-g64 + INT8 KV (#19)* | 9.00 | 5.36× | 2.79× | 3.0206 | +4.22% | 4/5 | 0.3042 | 1/16 / 1/16 | 149.76 MiB |
| **`AWQ W4-g32 + INT8 KV`** | **9.54** (`6.19 + 3.35`) | **5.06×** | **2.81×** | **2.9129** | **+0.50%** | 4/5 | **0.0941** | **16/16 / 16/16** | **156.09 MiB** |
| **`AWQ W4-g32 + KIVI-INT4 KV`** | **7.86** (`6.19 + 1.67`) | **6.14×** | **2.76×** | **2.9307** | **+1.11%** | 4/5 | **0.1019** | **16/16 / 16/16** | **116.72 MiB** |
| `AWQ W4-g64 + INT8 KV` | **9.00** (`5.65 + 3.35`) | **5.36×** | **2.79×** | 3.0059 | +3.71% | 4/5 | 0.1258 | **16/16 / 16/16** | 149.76 MiB |
| `AWQ W4-g64 + KIVI-INT4 KV` | **7.32** (`5.65 + 1.67`) | **6.59×** | **2.74×** | 3.0276 | +4.46% | 4/5 | 0.1171 | **16/16 / 16/16** | 110.39 MiB |
| `AWQ W4-g64 + W8 ends + KIVI-INT4` | **7.70** (`6.03 + 1.67`) | **6.27×** | **2.75×** | 3.0343 | +4.69% | **5/5** | 0.1329 | **16/16 / 16/16** | 114.82 MiB |
| `AWQ W4-g64 + W8 down + INT8` | **9.95** (`6.60 + 3.35`) | **4.85×** | **2.82×** | 2.9929 | +3.26% | 4/5 | 0.0870 | **16/16 / 16/16** | 160.84 MiB |

*(Note: `results.json` uses the conservative pre-Phase-3 attention estimates `3.435 ms` / `1.748 ms`, giving `9.62 ms` / `7.94 ms` for `AWQ W4-g32`; substituting the exact Phase 3 Verilator-verified `3.351 ms` / `1.672 ms` gives `9.54 ms` / `7.86 ms` above.)*

## 3. Key Findings

1. **Zero-leakage AWQ unlocks the sub-10 ms (`5×–6×`) near-lossless tier**:
   - **`AWQ W4-g32 + INT8 KV`** cuts PPL degradation from `+4.22%` (RTN) to **`+0.50%`**, cuts KL `3.2×` (`0.304 → 0.094`), and restores **`16/16` greedy match on BOTH prompts** at **`9.54 ms` (`5.06×` vs W8/FP16 central, `2.81×` fair)**!
   - **`AWQ W4-g32 + KIVI-INT4 KV`** hits **`7.86 ms` (`6.14×` vs W8/FP16 central, `2.76×` fair)** with **`+1.11%` PPL** and **`16/16` greedy match on BOTH prompts**!
2. **Even `AWQ W4-g64` restores `16/16` greedy generation** on both prompts (up from `1/16` RTN), reaching **`7.32 ms` (`6.59×`)** with KIVI-INT4 KV.

## Reproduction
```sh
/tmp/smollm2-multilayer.KfKnRG/venv/bin/python eval_awq_w4.py
```
Artifacts: [`eval_awq_w4.py`](eval_awq_w4.py), [`results.json`](results.json).
