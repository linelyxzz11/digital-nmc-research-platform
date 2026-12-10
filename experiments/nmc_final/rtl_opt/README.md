# Optimized NMC Attention RTL (`kv_root.sv` + `kv_shard.sv`)

This directory contains lossless, **100% bit-exact Q24** RTL optimizations for the SmolLM2-135M Near-Memory Computing (NMC) attention accelerator, targeting both:
1. **Attention Root (`kv_root.sv`)**: Crushing the 7,723-cycle shared-reciprocal merge/normalize/delivery phase down to **616 cycles** (**12.54× faster Root**, near the 576-cycle output streaming floor).
2. **Attention Shard (`kv_shard.sv`)**: Eliminating the serialized `FILL + 18-cycle COMPUTE` (30 cycles/token) bottleneck via ping-pong double buffering and overlapped `DOT || UPDATE` pipelining (**12 cycles/token FP16**, **9 cycles/token INT8/INT4**), reducing ingress SRAM staging by **2.36×** on FP16 and removing the 2-shard compute wall that would otherwise block 2×–4× faster quantized KV delivery (`INT8`/`INT4`) or faster DRAM schedules.

All builds and simulations were executed with **Verilator 5.050** in `/tmp/nmc_rtl_opt`, keeping `NMC_kv_attention_rtl_20261207/` completely untouched.

---

## 1. End-to-End 4K Replay Results (SmolLM2-135M Layer-0, 4,097 Positions)

All replays use the exact baseline DDR4-1600K Ramulator completion schedules (`operations`, `inventory +STRESS`, `operations_stress +STRESS`), 500 MHz assumed clock, and the unmodified `kv_attention_stream` external streaming interface.

| Configuration | Case | Total Cycles | Time @ 500 MHz | Root + Delivery | Root Speedup | Max Staged SRAM | Bit-Exact Q24 |
|---|---|---:|---:|---:|---:|---:|---:|
| Original restoring divider (`20261207`) | `operations` | 171,138 | 342.276 µs | 51,850 | — | 106,368 B | 576/576 |
| Shared reciprocal baseline (`reciprocal/`) | `operations` | 127,011 | 254.022 µs | 7,723 | 1.00× | 106,368 B | 576/576 |
| **Root-only opt** (`opt kv_root` + base `kv_shard`) | `operations` | **119,904** | **239.808 µs** | **616** | **12.54×** | 106,368 B | **576/576** |
| **Combined opt** (`opt kv_root` + `opt kv_shard`) | `operations` | **119,878** | **239.756 µs** | **616** | **12.54×** | **45,120 B**\* | **576/576** |
| Shared reciprocal baseline (`reciprocal/`) | `inventory +STRESS` | 127,587 | 255.174 µs | 8,299 | 1.00× | 106,368 B | 576/576 |
| **Root-only opt** | `inventory +STRESS` | **120,159** | **240.318 µs** | **871** | **9.53×** | 106,368 B | **576/576** |
| **Combined opt** | `inventory +STRESS` | **120,133** | **240.266 µs** | **871** | **9.53×** | **45,120 B**\* | **576/576** |
| Shared reciprocal baseline (`reciprocal/`) | `operations_stress +STRESS` | 127,587 | 255.174 µs | 8,299 | 1.00× | 106,368 B | 576/576 |
| **Root-only opt** | `operations_stress +STRESS` | **120,159** | **240.318 µs** | **871** | **9.53×** | 106,368 B | **576/576** |
| **Combined opt** | `operations_stress +STRESS` | **120,133** | **240.266 µs** | **871** | **9.53×** | **45,120 B**\* | **576/576** |

*\*`tb.sv` reports `max_staged_bytes = 43,584 B` (assuming 1,536 B active buffers); adding the extra +1,536 B for the second 768 B ping-pong buffer per shard gives **45,120 B** total (down **2.36×** from 106,368 B, well under the 512 KiB budget).*

- **Speedup vs centralized 4 GB/s link model (722.016 µs)**: **3.011×** (`239.756 µs` combined, `239.808 µs` root-only), up from `2.842×` (`reciprocal/`) and `2.11×` (original).
- **Cumulative cycle reduction vs contiguous baseline (198,411 cycles)**: **39.58%** (`119,878` cycles).
- **Directed unit test (`tb_reciprocal.sv`, with `cycle%13>=4` stalls)**: `576/576` exact words, `160` exact quotient corrections, **872 cycles** (down from ~8,299).
- **2-frame stream protocol test (`fpga/tb_stream.sv`, unmodified)**: Both frames pass back-to-back with backpressure in **923 cycles/frame** (root-only) and **915 cycles/frame** (combined), confirming clean rearm and identical external protocol.

---

## 2. Microarchitecture & 500 MHz Hardware Realism

### A. Pipelined Shared-Reciprocal Root (`kv_root.sv`)
In `reciprocal/kv_root.sv`, Root took 7,723 cycles because each head spent 90 cycles on a 1-bit/cycle restoring divider (`9 × 90 = 810`) and each of the 576 lanes spent 12 serialized cycles (`LANE + 5×ESTIMATE + 4×MULTIPLY_BACK + CORRECT + SEND = 6,912`).

Our optimized `kv_root.sv` separates the shard read port (`rd_head`, `rd_lane`) from the output tag (`head`, `lane`) inside `kv_attention_stream.sv` (keeping `kv_attention_stream`'s external ports 100% unchanged) and introduces three cleanly pipelined blocks:
1. **9-Cycle Head Metadata Prefetcher**: On `ready0 && ready1`, captures `first[0]`, `merge_factor[0]`, and `divisor[0]` immediately, then sweeps `rd_head = 1..8` over cycles 1..8 while Head 0's reciprocal runs, storing all 9 heads' metadata in a 9-entry register file (801 bits).
2. **Background Radix-4 (2-bit/cycle) Restoring Reciprocal Engine (33 cycles/head)**:
   - Because every nonempty local softmax has `divisor >= 2^24`, the first 24 restoring steps always yield quotient bit `0` and remainder `2^23`. Initializing `recip_rem = 64'd1 << 23` skips all 24 guaranteed-zero steps losslessly.
   - Two chained 65-bit compare-subtractors compute 2 quotient bits/cycle (33 cycles/head: 1 bit on step 0 + 32×2 bits on steps 1..32).
   - Head 1..8 reciprocals (33 cycles each) are **100% hidden** behind the 64-cycle lane stream of head `h-1`.
3. **6-Stage Pipelined Multiply-Correct Datapath (II = 1 word/cycle, stall-stable)**:
   - **S0**: Merge `num0/num1` (`scale_q24` 64×25 + add) and take `|merged|` + sign.
   - **S1**: Estimate partial products (`|num| * R`) split into four ~32×33 unsigned DSP-sized multipliers (`p00, p10, p01, p11`).
   - **S2**: 128-bit partial-product sum → `candidate = est_sum[127:64]`.
   - **S3**: Multiply-back partial products (`candidate * D`) split into four 32×32 unsigned multipliers (`b00, b10, b01, b11`).
   - **S4**: 128-bit partial-product sum → `back_prod`.
   - **S5**: Exact correction compare `(back_prod + D) <= (|num| << 24)` + conditional `+1` + sign restore → registered `{head, lane, output_word}`.
   - Global `pipe_advance = !s5_valid || output_ready` freezes all 6 stages cleanly under backpressure with zero dropped/unstable words, while the background reciprocal engine continues uninterrupted.
   - **Total Root + delivery latency**: `1 (meta0) + 33 (R0) + 6 (pipe fill) + 576 (stream) = 616 cycles`.

### B. Ping-Pong + Overlapped `DOT || UPDATE` Shard (`kv_shard.sv`)
In baseline `kv_shard.sv`, every token serialized `FILL` (12 cycles, `beat_ready = (state == FILL)`) and `COMPUTE` (`9 heads × (1 DOT + 1 UPDATE) = 18 cycles`), capping throughput at **30 cycles/token** (FP16) or **21–24 cycles/token** (INT4/INT8) and blocking `beat_ready` for 60% of the time.

Our optimized `kv_shard.sv` adds:
1. **Ping-Pong Double Buffering (`2 × 768 B` per shard, +1.5 KiB total SRAM)**: Ingress `FILL` writes `pos_buf[wr_buf]` independently while compute reads `pos_buf[dot_buf]`/`pos_buf[upd_buf]`. This eliminates ingress blocking during compute bursts, dropping peak staged SRAM on the 4K FP16 replay from `106,368 B` to `45,120 B` (including the ping-pong buffers).
2. **Overlapped `DOT || UPDATE` Pipeline (1 head/cycle = 9 cycles/token)**:
   - Separates the tiny `64 × (11×11-bit)` FP16 mantissa multiplier array + adder tree (`DOT`, Stage 0) from the `64 × (64×25-bit)` online-softmax `UPDATE` multiplier array (Stage 1).
   - `DOT(token t, head h+1)` executes in parallel with `UPDATE(token t, head h)`, and `DOT(token t+1, head 0)` from the alternate ping-pong buffer executes in parallel with `UPDATE(token t, head 8)` — **zero data hazards**, **100% bit-exact** arithmetic, and **2.0× compute throughput** (`18 → 9 cycles/token`).
   - Parameterized `BEATS_PER_TOKEN` (default `12` for FP16; `6` for INT8; `3` for INT4) to support quantized KV delivery seamlessly.

---

## 3. Shard Scaling Under 2×–4× Faster / Quantized KV Delivery (Verilator, 2,049 Tokens)

Measured cycle-accurately in Verilator (`tb_shard_scaling.sv`) against baseline `kv_shard` (`30 cyc/tok` FP16, `24 cyc/tok` INT8, `21 cyc/tok` INT4):

| Scenario | Beats/Tok | DRAM Cycles | Baseline Shard Cycles | Optimized Shard Cycles | Shard Speedup | Bottleneck |
|---|---:|---:|---:|---:|---:|---|
| FP16 1× DRAM | 12 | 119,239 | 119,252 | 119,244 | 1.00× | DRAM-bound |
| FP16 2× DRAM | 12 | 59,620 | 61,470 | **59,628** | 1.03× | Baseline compute-bound; Opt DRAM-bound |
| FP16 4× DRAM | 12 | 29,810 | 61,470 | **29,819** | **2.06×** | Baseline walled at 61.5K; Opt DRAM-bound |
| FP16 Peak (0 wait) | 12 | 0 | 61,470 | **24,598** | **2.50×** | Opt hits 12.00 cyc/tok ingress line rate |
| INT8 1× DRAM (6-beat) | 6 | 54,544 | 54,556 | 54,550 | 1.00× | Opt has 36K cyc compute headroom |
| INT8 2× DRAM (6-beat) | 6 | 27,272 | 49,176 | **27,280** | **1.80×** | Baseline walled at 49.2K; Opt DRAM-bound |
| INT8 Peak (0 wait) | 6 | 0 | 49,176 | **18,448** | **2.67×** | Opt hits 9.00 cyc/tok compute floor |
| INT4 1× DRAM (3-beat) | 3 | 22,081 | 43,029 | **22,088** | **1.95×** | **Unlocks INT4 DRAM without 4 shards!** |
| INT4 Peak (0 wait) | 3 | 0 | 43,029 | **18,445** | **2.33×** | Opt hits 9.00 cyc/tok compute floor |

---

## 4. Reproduction

Run the self-contained verification script (builds in `/tmp/nmc_rtl_opt`, verifies all 3,456 Q24 outputs bit-for-bit, runs directed + 2-frame stream + scaling tests, and regenerates `results.json` and `logs/`):

```sh
python3 "/Users/Admin/Documents/学院/computer architecture/NMC_autoresearch_20261209/rtl_opt/verify_rtl_opt.py"
```

To verify in an isolated directory (e.g., `/tmp/nmc_verify/rtl_opt`):

```sh
python3 "/Users/Admin/Documents/学院/computer architecture/NMC_autoresearch_20261209/rtl_opt/verify_rtl_opt.py" \
  --workdir /tmp/nmc_verify/rtl_opt --out-dir /tmp/nmc_verify/rtl_opt_out
```
