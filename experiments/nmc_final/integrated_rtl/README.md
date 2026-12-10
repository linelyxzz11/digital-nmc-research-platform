# Phase 3 Stacked Integrated NMC Attention RTL (`dram-sched` + `kv-quant` + `rtl-opt`)

This directory integrates and Verilator-verifies all three attention optimization tracks end-to-end on real SmolLM2-135M layer-0 4K attention (`4,097` positions, Ramulator 2.1 DDR4-1600K callbacks, 500 MHz assumed, strict `+STRESS` backpressure checks):

1. **Stacked Lossless FP16**: `dram-sched`'s `opt2_staggered64B_w8` and `opt5_prefetch_overlap_w8` + `rtl-opt`'s ping-pong overlapped `kv_shard.sv` + 616-cycle pipelined `kv_root.sv`.
2. **Stacked INT8 KV (`396 B/tok`, 661 warm / 3,435 cold)**: `dram-sched`'s `int8_sym_tok_w8_staggered64B_overlap` and `int8_sym_tok_w16_staggered256B_overlap` (plus `kv-quant`'s baseline `page4k_w8` for attribution) + our **3-stage 500 MHz-clean pipelined `kv_shard_int8_opt.sv`** + 616-cycle pipelined `kv_root.sv`.

All 15 full 4K Verilator replays (**8,640/8,640 Q24 output words**) pass **100% bit-exact** against their respective FP16 and INT8 reference outputs (`operations`, `inventory +STRESS`, `operations_stress +STRESS`).

---

## 1. End-to-End 4K Replay Results (500 MHz Assumed)

### A. Stacked Lossless FP16 (100% Bit-Exact vs `NMC_kv_attention_rtl_20261207/evidence/*_outputs.csv`)

| Configuration | Case | Total Cycles | Time (µs) | Root + Delivery | Speedup vs FP16 Central (`722.02 µs`) | vs Contiguous (`198,411`) | Max Staged SRAM\* | Bit-Exact Q24 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Shared-reciprocal baseline (`reciprocal/`) | `operations` | 127,011 | 254.022 | 7,723 | 2.842× | -35.99% | 106,368 B | 576/576 |
| `dram-sched` `opt5` + baseline RTL | `operations` | 124,688 | 249.376 | 7,723 | 2.895× | -37.16% | 137,728 B | 576/576 |
| `rtl-opt` combined + baseline DRAM | `operations` | 119,878 | 239.756 | 616 | 3.011× | -39.58% | 45,120 B | 576/576 |
| **Stacked `opt2_staggered64B_w8` + opt RTL** | `operations` | **117,970** | **235.940** | **616** | **3.060×** | **-40.54%** | **54,848 B** | **576/576** |
| **Stacked `opt2_staggered64B_w8` + opt RTL** | `inv` / `ops +STRESS` | **118,222** | **236.444** | **868** | **3.054×** | **-40.42%** | **54,848 B** | **576/576** |
| **Stacked `opt5_prefetch_overlap_w8` + opt RTL** | `operations` | **117,573** | **235.146** | **616** | **3.071×** | **-40.74%** | **64,704 B** | **576/576** |
| **Stacked `opt5_prefetch_overlap_w8` + opt RTL** | `inv` / `ops +STRESS` | **117,829** | **235.658** | **872** | **3.064×** | **-40.61%** | **64,704 B** | **576/576** |

*\*Includes `+1,536 B` for the second 768 B ping-pong buffer per shard (`tb.sv` reports `53,312 B` for `opt2` and `63,168 B` for `opt5`, down **2.13×** vs `137,728 B` on baseline `kv_shard`).*

### B. Stacked INT8 KV (`396 B/tok`, 100% Bit-Exact vs `kv-quant` INT8 RTL)

| Configuration | Case | Total Cycles | Time (µs) | Root + Delivery | vs FP16 NMC (`254.02 µs`) | vs FP16 Central (`722.02 µs`) | Fair vs INT8 Central (`341.06 µs`) | Max Staged SRAM | Bit-Exact Q24 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `kv-quant` INT8 `page4k_w8` + baseline Root | `operations` | 64,986 | 129.972 | 7,723 | 1.954× | 5.555× | 2.624× | 63,792 B | 576/576 |
| `kv-quant` `page4k_w8` + **opt INT8 RTL** | `operations` | **57,863** | **115.726** | **616** | **2.195×** | **6.239×** | **2.947×** | 63,792 B | **576/576** |
| `kv-quant` `page4k_w8` + **opt INT8 RTL** | `inv` / `ops +STRESS` | **58,119** | **116.238** | **872** | **2.185×** | **6.212×** | **2.934×** | 63,792 B | **576/576** |
| **Stacked `w8_staggered64B_overlap` + opt INT8 RTL** | `operations` | **55,850** | **111.700** | **616** | **2.274×** | **6.464×** | **3.053×** | **86,320 B** | **576/576** |
| **Stacked `w8_staggered64B_overlap` + opt INT8 RTL** | `inv` / `ops +STRESS` | **56,106** | **112.212** | **872** | **2.264×** | **6.434×** | **3.039×** | **86,320 B** | **576/576** |
| **Stacked `w16_staggered256B_overlap` + opt INT8 RTL** | `operations` | **55,848** | **111.696** | **616** | **2.274×** | **6.464×** | **3.053×** | **86,320 B** | **576/576** |
| **Stacked `w16_staggered256B_overlap` + opt INT8 RTL** | `inv` / `ops +STRESS` | **56,104** | **112.208** | **872** | **2.264×** | **6.435×** | **3.039×** | **86,320 B** | **576/576** |

---

## 2. 500 MHz-Clean 3-Stage Pipeline in `kv_shard_int8_opt.sv`

Directly addressing `@verifier`'s timing note from audit #18, `kv_shard_int8_opt.sv` breaks both single-cycle combinational chains in `kv_shard_int8.sv` while doubling compute throughput from 18 to **9 cycles/token** (1 head/cycle):
- **Stage 0 (`DOT`)**: Dedicated `64 × (11×8-bit)` Q-mantissa × `|K_int8|` multipliers + 127-node adder tree → registered `s1_dot_sum` (no `scale_k` chained after the adder tree).
- **Stage 1 (`SCALE_K & V_DEQUANT`)**: 1 scalar `scale_k` multiply → registered `s2_score`, in parallel with `64 × (8×11-bit)` V dequantization → registered `s2_v[0:63]` (no V-dequant chained before PV multiply). Releases the ping-pong buffer right after head 8.
- **Stage 2 (`UPDATE`)**: `exp_neg` + `64 × (64×25-bit)` PV multipliers using pre-dequantized `s2_v[0:63]` → online softmax state update.

---

## 3. Reproduction

Zero external Python dependencies (standard library only):

```sh
python3 "/Users/Admin/Documents/学院/computer architecture/NMC_autoresearch_20261209/integrated_rtl/verify_integrated_rtl.py"
```

For isolated verification (e.g., `/tmp/nmc_verify/integrated_rtl`):

```sh
python3 "/Users/Admin/Documents/学院/computer architecture/NMC_autoresearch_20261209/integrated_rtl/verify_integrated_rtl.py" \
  --workdir /tmp/nmc_verify/integrated_rtl --out-dir /tmp/nmc_verify/integrated_rtl_out
```
