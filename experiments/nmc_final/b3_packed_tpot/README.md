# Blocker B3 Resolution: Realizable Packed Linear, Shared-Scale AWQ Folding, and Dependency-Accurate 30-Layer Full-Token TPOT

This directory resolves **Codex Blocker B3** (and addresses **M2** direct-link sensitivity, **M3** W8 row-scale accounting, and **M4** matched-group RTN vs AWQ + 4K evaluation) for **SmolLM2-135M-Instruct** (`12fd25f77366fa6b3b4b768ec3050bf629380bac`) at batch=1, 4,096 context on DDR4-1600K (`tCK = 1.25 ns`) + 500 MHz NMC/host.

## 1. Shared-Scale AWQ W4-g32 Calibration & True Packed Uint4 GEMV Verification

In `shared_awq_packed.py`, every linear scale is legally folded into an existing upstream parameter with **zero per-projection runtime input rescaling**:

- **Shared `s_qkv` (576-dim)**: Jointly searched across `{q_proj, k_proj, v_proj}` and folded as `input_layernorm.weight /= s_qkv`. (Selected `alpha=0.5` in 29/30 layers, `0.25` in 1/30.)
- **Shared `s_ffn` (576-dim)**: Jointly searched across `{gate_proj, up_proj}` and folded as `post_attention_layernorm.weight /= s_ffn`. (Selected `alpha=0.5` in 28/30 layers, `0.25` in 2/30.)
- **GQA-safe `o_proj` (9 Q heads, 3 KV heads)**: Compares the reference `llm-awq` GQA rule (`o_skip`: skip folding, pure group-32 clipping) against a shared 192-dim KV-head fold (`o_gqa_shared`: folded into `v_proj` output rows and re-quantized). `o_skip` achieves lower PPL (`2.8401` vs `2.8549`) without perturbing `v_proj`.
- **Folded `down_proj` (1536-dim)**: `1/s_down` is folded into `up_proj` output rows, `up_proj` is re-quantized, and `s_down` is chosen by full quantized MLP output MSE (`y_mlp_ref - (silu(x @ W_gate_q^T) * (x @ W_up_folded_q^T)) @ W_down_q^T`).
- **True Packed Export & Hardware-Identical GEMV**: Weights are exported as packed `uint8` nibbles (`2 x uint4/byte`) plus FP16 group-32 scales and zero-points (`/tmp/nmc_b3_tpot/smollm2_shared_awq_w4g32_packed.pt`, exact 30-layer storage = **66,355,200 B = 63.2812 MiB**; W8 per-channel with `10,368 B/layer` FP16 row scales = **106,479,360 B = 101.5466 MiB**). `PackedW4G32Linear` executes the exact bank-side asymmetric GEMV:
  $$y_{\text{row}} = \sum_g \left( s_g \sum_{i \in g} x_i q_i + z_g \sum_{i \in g} x_i \right)$$
  **Numerical equivalence vs dequantized FP32 forward across all 5 prompts**:
  - `max_abs_logit_error = 1.802e-4` (mean `1.936e-5`), verified exact to FP32 accumulation order.

### Accuracy: Matched-Group RTN W4-g32 vs Shared-Scale AWQ W4-g32 (5-Prompt + True 4K + Quantized `lm_head`)

Calibration uses 285 strictly independent tokens (zero overlap with eval prompts). Reference FP32 + FP16-storage KV PPL = **2.8984** (1,139 scored tokens).

| Configuration (True Packed Execution) | 5-Prompt PPL | $\Delta$PPL | Top-1 (5) | Mean KL | 512 Gen-16 (ops / inv) | **4K `ops_4096` Gen-16 (top1)** | **4K `inv_4096` Gen-16 (top1)** |
|---|---:|---:|---:|---:|---|---|---|
| **W8 (with row scales) + INT8 KV** | 2.8994 | +0.03% | 5/5 | 0.00243 | 16/16 / 15/16 | **16/16** (`True`) | **16/16** (`True`) |
| **Matched RTN W4-g32 + INT8 KV** | 3.2994 | +13.84% | 4/5 | 0.41177 | 3/16 / 16/16 | **1/16** (`True`) | **16/16** (`True`) |
| **Matched RTN W4-g32 + KIVI4 KV** | 3.3230 | +14.65% | 5/5 | 0.32379 | 15/16 / 16/16 | — | — |
| **Shared-AWQ W4-g32 (`o_skip`) + INT8 KV** | **2.8401** | **-2.01%** | 4/5 | 0.08591 | **16/16 / 16/16** | **16/16** (`True`) | **16/16** (`True`) |
| **Shared-AWQ W4-g32 (`o_skip`) + KIVI4 KV** | **2.8466** | **-1.79%** | 4/5 | 0.11880 | 15/16 / 16/16 | **16/16** (`True`) | **16/16** (`True`) |
| **Shared-AWQ W4-g32 (`o_gqa`) + INT8 KV** | 2.8549 | -1.50% | 4/5 | 0.07656 | 16/16 / 16/16 | — | — |
| **Shared-AWQ W4-g32 + INT8 KV + W8 `lm_head`** | **2.8403** | **-2.00%** | 4/5 | 0.08948 | **16/16 / 16/16** | **16/16** (`True`) | **16/16** (`True`) |
| **Shared-AWQ W4-g32 + INT8 KV + W4 `lm_head`** | 2.8452 | -1.84% | 3/5 | 0.13428 | 16/16 / 1/16 | — | — |

**Key findings:**
1. At **matched group-32 metadata** (`0.625 B/weight`), Shared-Scale AWQ eliminates RTN's `+13.84%` PPL blowup and `1/16` 4K `operations_4096` collapse, achieving **16/16** exact greedy token match on both 4K prompts.
2. Quantizing the `49,152 x 576` vocabulary projection (`lm_head`) to **W8 per-channel** preserves accuracy completely (`2.8401 -> 2.8403` PPL, `16/16` on both 4K prompts), whereas uncalibrated W4-g32 `lm_head` degrades `inventory_512` greedy match (`1/16`, top-1 `3/5`). **Bank-side W8 `lm_head`** is therefore the accuracy-safe default.

---

## 2. Dependency-Accurate Single-Timeline 30-Layer + `lm_head` + Host-Ops Ramulator 2.1 TPOT

`tpot_sim.cpp` drives a **single continuous Ramulator 2.1 DDR4-1600K instance** (`ddr4_config.json`, 4 bank groups x 4 banks, 8 banks for 2-shard staggered 256 B reads, Bank 15 for causal KV appends) across all 30 layers + embedding lookup + final RMSNorm + `lm_head` (`49,152 x 576`) + argmax.

- **Strict dependency barriers**: Per layer: `RMSNorm -> Act prep/bcast -> QKV -> tail -> RoPE + KV quant -> Attention (cold KV reads + Bank-15 append + verified 9-cyc/tok II=1 shard compute + 616-cyc Root) -> Act prep/bcast -> O_proj -> tail -> Residual -> RMSNorm -> Act prep/bcast -> Gate/Up -> tail -> SwiGLU -> Act prep/bcast -> Down_proj -> tail -> Residual`. `O_proj` strictly waits for Attention; `Down_proj` strictly waits for SwiGLU.
- **Exact metadata accounting**: Charges all `10,368 B/layer` (`311,040 B/30L`) of W8 FP16 row scales and full W4-g32 FP16 scale+zp metadata (`0.625 B/weight`), plus W4 activation group-sum prep (`x_sum`) and host-link broadcast/output readback tails.
- **Reference W8 + FP16 KV (4 GB/s centralized)**: 30L Block = **48.453 ms**, Full-Token TPOT (incl. W8 `lm_head`) = **55.581 ms**.

### 30L Block & Full-Token TPOT at 4,096 Context (Real Ramulator 2.1 Replay)

| Configuration | 30L Block (ms) | `lm_head` (ms) | **Full TPOT (ms)** | Row Hit | vs W8+FP16 (4G) | vs Same-Prec (4G) | vs Direct (8G) | vs Direct (12.8G) | 4K Tied DRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **W8 + INT8 KV (Bank W8 `lm_head`)** | 12.340 | 2.305 | **14.646** | 98.06% | 3.79x | 3.01x | 1.51x | 0.99x | 175.05 MiB |
| W8 + INT8 KV (Host 4G W8 `lm_head`) | 12.340 | 7.103 | 19.467 | 98.06% | 2.86x | 2.27x | 1.14x | 0.74x | 175.05 MiB |
| **AWQ W4-g32 + INT8 KV (Bank W8 `lm_head`)** | 9.112 | 2.305 | **11.419** | 98.11% | **4.87x** | **2.99x** | 1.50x | 0.98x | 136.78 MiB |
| AWQ W4-g32 + INT8 KV (Bank W4 `lm_head`) | 9.112 | 1.436 | 10.550 | 98.12% | 5.27x | 2.98x | 1.49x | 0.98x | 126.56 MiB |
| AWQ W4-g32 + INT8 KV (Host 4G W8 `lm_head`) | 9.112 | 7.103 | 16.240 | 98.11% | 3.42x | 2.10x | 1.06x | 0.69x | 136.78 MiB |
| AWQ W4-g32 + INT8 KV (Host 4G W4 `lm_head`) | 9.112 | 4.424 | 13.561 | 98.12% | 4.10x | 2.32x | 1.17x | 0.76x | 126.56 MiB |
| **AWQ W4-g32 + KIVI4 KV (Bank W8 `lm_head`)** | **7.441** | 2.305 | **9.748** | 98.01% | **5.70x** | **2.97x** | 1.50x | 1.04x | 117.09 MiB |
| **AWQ W4-g32 + KIVI4 KV (Bank W4 `lm_head`)** | **7.441** | 1.436 | **8.879** | 98.02% | **6.26x** | **2.96x** | 1.49x | 1.04x | 106.88 MiB |
| AWQ W4-g32 + KIVI4 KV (Host 4G W8 `lm_head`) | 7.441 | 7.103 | 14.569 | 98.01% | 3.81x | 1.99x | 1.00x | 0.69x | 117.09 MiB |
| AWQ W4-g32 + KIVI4 KV (Host 4G W4 `lm_head`) | 7.441 | 4.424 | 11.890 | 98.02% | 4.67x | 2.21x | 1.11x | 0.78x | 106.88 MiB |

### Operator Breakdown for Recommended Pareto Point (`w4g32_int8_bank_lmw8`, 11.419 ms TPOT)
- **30L Linear DRAM (QKV + O + Gate/Up + Down)**: `0.844 + 0.507 + 2.692 + 1.348 = 5.391 ms` (47.2%)
- **30L Attention (cold INT8 KV + append + Root)**: `3.328 ms` (29.1%)
- **Bank-side W8 `lm_head` + on-the-fly argmax**: `2.305 + 0.0001 = 2.305 ms` (20.2%)
- **All 30L host/control/tail ops** (RMSNorm `0.038`, act prep/bcast `0.126`, linear tails `0.095`, RoPE+KVquant `0.025`, Residual `0.017`, SwiGLU `0.092`, embed+final norm `0.001`): `0.394 ms` (3.5%)
- **Exact sum check**: `sum_check_ms == full_token_tpot_ms == 11.4191 ms`.

### Key Architectural Takeaways (Addressing Codex B3 & M2)
1. **`lm_head` placement is decisive**: Leaving W8 `lm_head` (`28.4 MB`) behind the 4 GB/s host link adds `+4.80 ms` (`7.103` vs `2.305 ms`), dropping same-precision speedup from `2.99x` to `2.10x`. Executing `lm_head` bank-side with per-shard streaming `(max_logit, max_idx)` reduction eliminates both the `28.4 MB` weight transfer and the `98 KB` logit readback (`16 B` returned).
2. **Topology-honest direct-link sensitivity (M2)**: Against a matched-precision centralized host behind a 4 GB/s link, bank-side NMC achieves **2.96x–3.01x** full-token speedup. Against an 8 GB/s link it achieves **1.49x–1.51x**, and against an idealized 12.8 GB/s direct-attached 128-MAC accelerator it is **0.98x–0.99x** (INT8 KV) and **1.04x** (KIVI4 KV, where the 2-shard II=1 attention pipeline avoids the 128-MAC centralized compute floor of `2.212 ms`).
3. **256 MiB DRAM capacity**: All configurations fit comfortably within 256 MiB at 4K context with tied embeddings (`106.9–175.1 MiB`), and all W4-g32 configurations also fit at 4K even with untied FP16 embeddings (`+54.0 MiB`) or at 8K tied (`153.3–183.2 MiB`).

---

## 3. Files & Exact Reproduction Commands

- `shared_awq_packed.py` — Shared-scale AWQ W4-g32 calibration, packed uint4 export, packed GEMV verification, 5-prompt & 4K eval.
- `tpot_sim.cpp` — Single-timeline 30-layer + `lm_head` + host-ops Ramulator 2.1 C++ simulator.
- `run_tpot_sim.py` — Parallel 10-case Ramulator sweep + matched same-precision 4/8/12.8 GB/s baseline calculator.
- `shared_awq_packed_results.json`, `tpot_sim_results.json`, `results.json` — Raw and combined machine-readable results.

### Reproduce Everything
```bash
cd "/Users/Admin/Documents/学院/computer architecture"

# 1. Build dependency-accurate 30L + lm_head Ramulator 2.1 simulator
mkdir -p /tmp/nmc_b3_tpot
RAM=/tmp/nmc-kv-bank.QpXsCp/ramulator2
clang++ -std=c++20 -O3 \
  -I"$RAM/src" -I"$RAM/ext/yaml-cpp/include" -I"$RAM/ext/spdlog/include" -I"$RAM/ext/argparse/include" \
  "NMC_autoresearch_20261209/b3_packed_tpot/tpot_sim.cpp" \
  -L"$RAM" -lramulator -Wl,-rpath,"$RAM" \
  -o /tmp/nmc_b3_tpot/tpot_sim

# 2. Run all 10 Ramulator 2.1 TPOT cases (~24 s)
/tmp/smollm2-multilayer.KfKnRG/venv/bin/python \
  "NMC_autoresearch_20261209/b3_packed_tpot/run_tpot_sim.py"

# 3. Run Shared-Scale AWQ calibration, packed uint4 export, GEMV check, and 5-prompt + 4K eval (~5 min)
/tmp/smollm2-multilayer.KfKnRG/venv/bin/python -u \
  "NMC_autoresearch_20261209/b3_packed_tpot/shared_awq_packed.py"
```
