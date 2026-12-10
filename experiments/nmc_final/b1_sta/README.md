# Codex Blocker B1 — 500 MHz Timing Closure, Structural Synthesis & Pipelined RTL Prototypes

## 1. Executive Summary & Honest Sign-Off Status

**Sign-off Status:** `OPEN_PENDING_PROPRIETARY_PNR_STA`

- **What is locally available:** `yosys 0.67+post` (with `yosys-abc` and Xilinx UltraScale+ `xcup` / 7-Series / ECP5 / Gowin techlibs), `verilator 5.050`, `iverilog`, `python3 3.13.14`.
- **What is NOT installed locally:** `opensta`, `nextpnr`, `vivado`, proprietary HX1P35 place-and-route, and foundry `.lib` standard-cell libraries. Consequently, **2.0 ns (500 MHz) post-route slack and achievable $f_{\max}$ cannot be signed off on this machine**; absolute latency claims at 500 MHz must remain labeled as *modeled* until proprietary HX1P35 P&R or ASIC OpenSTA sign-off is executed using [`constraints/nmc_attention_500mhz.sdc`](constraints/nmc_attention_500mhz.sdc) and [`constraints/run_sta_signoff.tcl`](constraints/run_sta_signoff.tcl).
- **What we proved with real tool measurements:**
  1. **All 4 baseline RTL modules structurally violate 500 MHz (2.0 ns).** Real Yosys 0.67 Xilinx UltraScale+ (`synth_xilinx -family xcup`) synthesis and register-to-register longest topological path (`ltp`) measurements confirm Codex Review B1's exact objections:
     - `kv_root.sv` chains **3 serial DSP48E2 multipliers + 55 CARRY4 + 15 LUT6 (`LTP = 74`)** in a single cycle on the head-metadata path (`max0/max1 -> first_comb -> exp_neg -> scale_q24 -> merged_den_comb`).
     - All three shards (`kv_shard.sv`, `kv_shard_int8_opt.sv`, `kv_shard_kivi4.sv`) chain **3 serial DSP48E2 multipliers + 54 CARRY4 + 18 LUT6 (`LTP = 75`)** in a single `UPDATE` cycle (`score/max cmp/sub -> exp_neg (2 serial muls) -> factor -> 64×25 PV mul -> round + acc`).
     - All three shards chain a **6-level 90-bit `DOT` adder tree (`LTP = 35`, 19 LUT6 + 16 CARRY4)** directly after lane multiply/shift (`LTP = 32..39`, 1 DSP48E2 + 23–24 CARRY4 + 8–15 LUT6) in one cycle.
  2. **All 4 drop-in pipelined RTL prototypes (`b1_sta/rtl/`) eliminate every chained-multiplier path and pass 576/576 bit-exact Q24 Verilator verification** across FP16, INT8, and KIVI-INT4 (normal + `+STRESS` backpressure) with only **+52 to +53 cycles (+0.044% to +0.187%)** total latency overhead, because the 9-head round-robin schedule provides a **9-cycle per-head recurrence distance** that absorbs deep `UPDATE` pipelining at **II = 1 (9 cycles/token, zero throughput penalty)**.

---

## 2. Yosys 0.67 Xilinx UltraScale+ (`xcup`) Structural Synthesis & Critical-Path Depth

### 2.1 Full-Module Resource Counts (Measured via Yosys 0.67 `xcup` DSP48E2 Mapping)

| Module | Role | DSP48E2 (1 inst) | 2-Shard + Root DSP48E2 | Memory Bits | Coarse Cells / LUT+FF |
|---|---|---:|---:|---:|---|
| `kv_root` (baseline) | Merge + Reciprocal | **52** | — | 0 | 4,623 LUT, 3,858 FF, 668 CARRY4 |
| `kv_root_pipe` (B1 fix) | Pipelined Root | **52** | — | 0 | 4,562 LUT (-1.3%), 4,764 FF (+906), 649 CARRY4 |
| `kv_shard` (FP16) | 64-lane FP16 shard | **458** | **968** | 55,616 | 1,106 add/sub, 0 soft_mul |
| `kv_shard_int8_opt` (INT8) | 64-lane INT8 shard | **526** | **1,104** | 49,664 | 920 add/sub, 0 soft_mul |
| `kv_shard_kivi4` (KIVI-INT4) | 64-lane INT4 shard | **714** | **1,480** | 59,074 | 1,998 add/sub, 0 soft_mul |

*Note on KIVI-INT4 DSP count:* Despite the original RTL comment claiming "ZERO chained multipliers", KIVI-INT4 instantiates the largest DSP48E2 footprint (**714/shard = 1,480 total**) because Stage 1 `DOT` multiplies 64-bit Q24 dequantized keys by 11-bit query mantissas (4 DSP48E2/lane = 256) on top of 128 DEQUANT muls (128) and 64×(64×25) PV muls (384) + `exp_neg`/den.

### 2.2 Baseline vs. Pipelined Critical-Path Depth (`ltp`, Register-to-Register, Full `synth_xilinx -family xcup`)

| Path / Module | Baseline LTP | Baseline Hops (DSP / CARRY / LUT) | Pipelined LTP | Pipelined Hops (DSP / CARRY / LUT) | Depth / LUT Reduction |
|---|---:|---|---:|---|---|
| **`kv_root` (full module)** | **74** | **3 DSP** + 55 CARRY + 15 LUT + 1 IOBUF | **37** | **0 DSP** + 33 CARRY + 4 LUT | **-50% LTP**, 3→0 DSPs |
| **Shard `UPDATE` (1 lane + exp + den)** | **75** | **3 DSP** + 54 CARRY + 18 LUT | **36** | **1 DSP** + 26 CARRY + 8 LUT | **-52% LTP**, 3→1 DSP |
| **Shard `DOT` 64-lane 90b tree** | **35** | 0 DSP + 16 CARRY + **19 LUT** | **24** | 0 DSP + 17 CARRY + **7 LUT** | **-31% LTP**, -63% LUT depth, -48% LUTs (24,289→12,620) |
| **INT8 `SCALE_K` (90×11 + sh + rnd)** | **36** | **1 DSP** + 19 CARRY + **16 LUT** | **22** | **0 DSP** + 19 CARRY + **3 LUT** | **-39% LTP**, -81% LUT depth, -56% LUTs (699→305) |
| **Root Reciprocal (`r4` → `r2`)** | **27** | 0 DSP + 17 CARRY + **10 LUT** | **18** | 0 DSP + 16 CARRY + **2 LUT** | **-33% LTP**, -80% LUT depth, -61% LUTs (482→190) |
| **FP16 `DOT` lane (isolated)** | 32 | 0 DSP + 24 CARRY + 8 LUT | 32 (isolated from tree) | Decoupled from 6-level tree | Breaks `mul+sh -> 6x90b add` |
| **INT8 `DOT` lane (isolated)** | 34 | 1 DSP + 24 CARRY + 9 LUT | 34 (isolated from tree) | Decoupled from 6-level tree | Breaks `mul+sh -> 6x90b add` |
| **KIVI4 `DOT` lane (isolated)** | 39 | 1 DSP + 23 CARRY + 15 LUT | 39 (isolated from tree) | Decoupled from 6-level tree | Breaks `64x11 mul+sh -> 6x90b add` |
| **KIVI4 `DEQUANT` lane (isolated)** | 29 | 1 DSP + 17 CARRY + 11 LUT | 29 (already Stage 0) | — | — |

---

## 3. Pipelined RTL Prototypes & Verilator 576/576 Bit-Exactness

All 4 drop-in prototypes live in `NMC_autoresearch_20261209/b1_sta/rtl/`:
- [`rtl/kv_root_pipe.sv`](rtl/kv_root_pipe.sv): 4-stage metadata prefetcher (`M0..M3`), 1-bit/cycle radix-2 reciprocal (65 cyc/head, single 65-bit sub/cmp), split `S0a/S0b` and `S5a/S5b` lane stages.
- [`rtl/kv_shard_pipe.sv`](rtl/kv_shard_pipe.sv): 3-stage `DOT` (`D0` mul+V-load into 8-entry `v_ring`, `D1` 64→8 tree, `D2` 8→1+round) + 5-stage `UPDATE` (`U0` max/LUT -> `U1` exp interp -> `U2` exp scale -> `U3` PV+den mul -> `U4` round+acc).
- [`rtl/kv_shard_int8_pipe.sv`](rtl/kv_shard_int8_pipe.sv): 3-stage `DOT` + 16-entry `v_ring` + 2-stage `SCALE_K` (`S1a` 90×11 mul -> `S1b` shift+sign+round) + 5-stage `UPDATE`.
- [`rtl/kv_shard_kivi4_pipe.sv`](rtl/kv_shard_kivi4_pipe.sv): `DEQUANT` + 3-stage `DOT` + 8-entry `v_ring` + 5-stage `UPDATE`.

### End-to-End 4K Verilator 5.050 Verification (Real SmolLM2-135M Layer-0 + Ramulator DDR4-1600K)

| Workload (Operations, 4,097 tokens) | Baseline Cycles | Pipelined Cycles | Delta Cycles (%) | Shard Done (S0 / S1) | Root + Delivery | `+STRESS` Cycles | Bit-Exact Q24 (Normal / Stress) |
|---|---:|---:|---:|---|---:|---:|---|
| **FP16** (`opt5_prefetch_overlap_w8`) | 117,573 | **117,625** | +52 (+0.044%) | 116,904 / 116,963 | 662 | 117,871 | **576/576 / 576/576** |
| **INT8** (`w16_staggered256B_overlap`) | 55,848 | **55,901** | +53 (+0.095%) | 55,204 / 55,239 | 662 | 56,147 | **576/576 / 576/576** |
| **KIVI-INT4** (`staggered256B_w16`) | 27,868 | **27,920** | +52 (+0.187%) | 27,230 / 27,258 | 662 | 28,168 | **576/576 / 576/576** |

---

## 4. Residual Timing Risks Remaining for Proprietary HX1P35 / ASIC Sign-Off

1. **64×25-bit PV multiplier in `U3` (`LTP = 36`, 1 DSP48E2 + 26 CARRY4 + 8 LUT):** Even after separating `exp_neg` from `PV`, a single-cycle 64×25 signed product uses 6 DSP48E2s + 26 CARRY4s. Because the 9-head revisit window has 4 unused cycles of slack (U0..U4 = 5 stages < 9), splitting `U3` into 2 cycles (`DSP48E2 MREG/PREG` partial products + sum) or narrowing PV width is straightforward before final P&R.
2. **Aggregate DSP48E2 budget:** 2 shards + Root require **968 (FP16)**, **1,104 (INT8)**, or **1,480 (KIVI-INT4)** DSP48E2s, which must be checked against the target HX1P35 DSP capacity.
3. **High-fanout nets & inter-module boundaries:** `u3_factor` (25-bit broadcast to 64 lanes), `kv_root` `pipe_advance` stall fanout across 8 stages, and the `inspect_head/lane -> inspect_max/den/num` Shard→Root read interface must be closed in top-level P&R with real SRAM/reorder buffers under [`constraints/nmc_attention_500mhz.sdc`](constraints/nmc_attention_500mhz.sdc).

---

## 5. Exact Reproducible Commands

```bash
# 1. Baseline & pipelined kv_root Xilinx UltraScale+ (xcup) synthesis + LTP
python3 NMC_autoresearch_20261209/b1_sta/scripts/yosys_synth.py --module kv_root --mode xcup --out /tmp/nmc_b1_sta/base_kv_root.json

# 2. All critical-path stage benchmarks (baseline vs pipelined, xcup + LTP)
python3 NMC_autoresearch_20261209/b1_sta/scripts/synth_subpaths.py

# 3. Rebuild results.json
python3 NMC_autoresearch_20261209/b1_sta/scripts/build_b1_results.py
```

Verilator 576/576 bit-exactness verification commands for FP16, INT8, and KIVI-INT4 use the existing testbenches (`tb_full.sv`, `tb_int8_opt.sv`, `tb_kivi4.sv`) with `b1_sta/rtl/kv_*_pipe.sv` substituted in place of the baseline modules and `/tmp/nmc_codex_review/` fixtures.
