# Stacked KIVI-INT4 NMC Attention RTL (`kv_shard_kivi4.sv` + 616-cyc `kv_root.sv` + Staggered DDR4)

## Overview
This directory contains the end-to-end **Verilator 5.050 + Ramulator 2.1 DDR4-1600K** prototype for **KIVI-INT4** (`k4asym_ch64_v4asym_g32 + 4 FP16 sinks`, `228 B/tok`, `1,140` warm / `2,956` cold tokens, `10,532` 64B bursts = **4.28× DRAM reduction vs FP16**), stacking all three optimization layers:
1. **`kv-quant` (`kv_shard_kivi4.sv`)**: KIVI-style per-channel asymmetric INT4 K (64-token tiles) + per-token group-32 asymmetric INT4 V + 4 warm FP16 sink tokens, using a **500 MHz-clean 3-stage II=1 pipeline (`DEQUANT -> DOT -> UPDATE`)** with **ZERO chained multipliers in any stage**:
   - **Stage 0 (`DEQUANT`)**: 64× tiny `4b × 11b` K-dequant + 64× tiny `4b × 11b` V-dequant (or FP16 bypass for warm sink tokens) → pipeline registers `k_q24_d[0:63]`, `v_q24_d[0:63]`.
   - **Stage 1 (`DOT`)**: 64× `Q24 × 11b q_mant` + 6-level adder tree → pipeline register `score` + pass `v_q24_u[0:63]`.
   - **Stage 2 (`UPDATE`)**: 64× `64b × 25b` PV multiply-accumulate + online softmax update.
   - Ping-pong `2 × 192 B` quantized data buffers (`3` 64B beats/token) overlap `FILL` with `DEQUANT/DOT/UPDATE` at **9 cycles/token steady state** (`~18.4k` compute cycles for 2,049 tokens), completely eliminating the 2-shard compute wall at INT4!
2. **`rtl-opt` (`NMC_autoresearch_20261209/rtl_opt/kv_root.sv`)**: Unmodified 616-cycle radix-4 pipelined shared-reciprocal Root.
3. **`dram-sched` (`NMC_autoresearch_20261209/dram_sched/quant_traces/`)**: Staggered 8 KiB open-row 64B/256B bank-group striping (`12.37 GB/s`) with causal Q-ingress DRAM prefetch and Bank-15 append overlap.

## Verified End-to-End Results (Verilator 5.050 + Ramulator 2.1, SmolLM2-135M Layer-0 4K)

| Configuration | `operations` Cycles (`µs` @ 500 MHz) | `inventory +STRESS` (`µs`) | `done0` / `done1` | Root + Deliv | Max Staged (≤512 KiB) | vs FP16 NMC (`254.02 µs`) | vs FP16 Central (`722.02 µs`) | Fair vs KIVI4 Central (`169.44 µs`) | vs KIVI4 SW Ref (`max_abs`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kivi4_page_interleaved_w16` | **28,754** (`57.508 µs`) | 29,010 (`58.020 µs`) | 27,930 / 28,138 | 616 | 120,032 B | **4.42×** | **12.55×** | **2.95×** | `6.63e-6` |
| `kivi4_staggered64B_overlap_w8` | **27,870** (`55.740 µs`) | 28,126 (`56.252 µs`) | 27,227 / 27,254 | 616 | 137,568 B | **4.56×** | **12.95×** | **3.04×** | `6.63e-6` |
| `kivi4_staggered256B_overlap_w16` | **27,868** (`55.736 µs`) | 28,124 (`56.248 µs`) | 27,224 / 27,252 | 616 | 137,632 B | **4.56×** | **12.95×** | **3.04×** | `6.63e-6` |

- **Bit-exactness**: **576/576 bit-exact Q24 words** across all 6 cross-schedule and `+STRESS` backpressure checks (`operations` vs `operations_stress`, and `page_interleaved_w16` vs `staggered64B_overlap_w8` / `staggered256B_overlap_w16` on both `operations` and `inventory`).
- **Numerical fidelity**: RTL Q24 matches the FP64 KIVI-INT4 software oracle to `max_abs = 6.63e-6` (pure Q24 fixed-point rounding, matching the FP16 RTL's `6.45e-6`), and full 30-layer SmolLM2-135M accuracy retains **16/16 exact greedy generation match** on both `operations` and `inventory` (`ΔPPL64 = -0.61% / +0.76%`).

## Reproduction

```sh
RTL_REF="/Users/Admin/Documents/学院/computer architecture/NMC_kv_attention_rtl_20261207"
RTL_OPT="/Users/Admin/Documents/学院/computer architecture/NMC_autoresearch_20261209/rtl_opt"
INT4_DIR="/Users/Admin/Documents/学院/computer architecture/NMC_autoresearch_20261209/kv_quant/int4_rtl"
DRAM_Q="/Users/Admin/Documents/学院/computer architecture/NMC_autoresearch_20261209/dram_sched/quant_traces"
PY=/tmp/smollm2-multilayer.KfKnRG/venv/bin/python
OUT=/tmp/nmc_kv_quant_int4

mkdir -p "$OUT"
$PY "$RTL_REF/make_exp.py" > "$OUT/exp_constants.svh"
verilator --binary --timing --unroll-count 128 -j 6 -I"$OUT" --top-module tb_kivi4 \
  --Mdir "$OUT/build_3stg" -o "$OUT/sim_kivi4" \
  "$RTL_REF/kv_math.sv" "$INT4_DIR/kv_shard_kivi4.sv" "$RTL_OPT/kv_root.sv" "$INT4_DIR/tb_kivi4.sv"

# Example: staggered256B_overlap_w16
APP_W16=$($PY -c "import json; d=json.load(open('$DRAM_Q/summary.json')); print(next(x['dram']['append_done_cycle'] for x in d if x['name']=='kivi4_ch64_s4_w16_staggered256B_overlap'))")
$PY "$INT4_DIR/prepare_kivi4.py" \
  --trace "$DRAM_Q/kivi4_ch64_s4_w16_staggered256B_overlap/trace.txt" \
  --callbacks "$DRAM_Q/kivi4_ch64_s4_w16_staggered256B_overlap/dram.csv" \
  --append-done-dram "$APP_W16" --prefetch-mode --family operations --out "$OUT/staggered_w16_operations"
"$OUT/sim_kivi4" "+CASE_DIR=$OUT/staggered_w16_operations" > "$OUT/staggered_w16_operations/rtl.log"
$PY "$INT4_DIR/verify_kivi4.py"
```
