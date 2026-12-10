# DRAM Scheduling, Bank-Group Layout, and Prefetch Overlap (`dram-sched`)

Optimization of DDR4-1600K x64 KV-cache scheduling, bank-group placement, credit arbitration, and host-ingress/append overlap for SmolLM2-135M-Instruct layer-0 4K-context attention, verified end-to-end with pinned Ramulator 2.1 (`7bead6cb7c4b03e095c6d4769ae3181a8e0bf6da`) and Verilator 5.050 (`reciprocal/kv_root.sv`).

## Root-Cause Findings (FP16 Baseline = 190,167 DRAM cycles / 127,011 RTL cycles)

1. **Same-Bank-Group Lockstep (`tCCD_L = 5` vs `tCCD_S = 4`)**:
   In the baseline `page_interleaved` 2-shard layout, Shard 0 uses banks `(0, 4, 8, 12)` and Shard 1 uses `(1, 5, 9, 13)` in the **exact same bank-group order** (`BG 0 -> 1 -> 2 -> 3`). Both shards simultaneously hammer the same bank group, forcing `tCCD_L = 5` cycles instead of `tCCD_S = 4` cycles whenever their bursts interleave. Simply rotating Shard 1's bank order to `(9, 13, 1, 5)` (`BG 2 -> 3 -> 0 -> 1`, zero hardware change) immediately saves **2,315 DRAM cycles** (`190,167 -> 187,852`) and cuts shard tail imbalance from `284` to `29` DRAM cycles.
2. **Simultaneous Row-Boundary Stalls (`tRP + tRCD = 22` cycles)**:
   DDR4-1600K rows are **8 KiB** (128 bursts). Striping 64 B bursts across each shard's 4 bank groups with **staggered 8 KiB row boundaries** (bank `k` starts at offset `k * 2 KiB` within Row 0) ensures:
   - Consecutive reads always alternate bank groups (`100% tCCD_S = 4`),
   - Only one bank ever crosses a row boundary at a time while the other 3 bank groups stream open-row hits, completely hiding `tRP + tRCD`.
   - At the **exact same `window = 8` credits and 2 shards**, `staggered_row8k_64B` reaches **`187,130` DRAM cycles (12.329 GB/s)** — **99.65%** of the theoretical DDR4-1600K data+refresh ceiling (`180,240` data + `30 * 208` refresh = `186,480` DRAM cycles = `12.372 GB/s`). Adding a shared 8-credit pool reaches **`187,083` DRAM cycles (12.332 GB/s, 99.68% of ceiling)**.
3. **Shard Scaling (2 vs 4 vs 8 shards)**:
   For FP16, 2 shards already saturate the DDR4-1600K channel (`187,083` vs `187,089` for 4 shards and `187,100` for 8 shards). Additional shards add zero DRAM bandwidth for FP16, but 4 shards (or 2x shard compute) becomes essential once `kv-quant` reduces KV size to <=256 B/token.
4. **Causal Q-Ingress DRAM Prefetch + Bank-15 Append Overlap**:
   In the baseline, DDR4 sits idle for 384 RTL cycles while `2 * 1,152 B` Q + `768 B` append stream over the 8 B/cycle host link, and cold reads wait an extra 92 DRAM cycles for 12 serial append writes. Because cold KV addresses (`0..3754`) are known at cycle 0, starting DRAM cold prefetch at cycle 0 and issuing the 12 append writes causally at DRAM cycle `615` (`768.75 ns > 384 * 2 ns`) to idle Bank 15 row 2048 saves another **425 RTL cycles** (total **-2,323 RTL cycles**, `127,011 -> 124,688`, **2.895x** vs 722.016 µs centralized), with `max_staged_bytes = 137,728 B` (<27% of the 512 KiB SRAM budget).

## Verified End-to-End RTL Results (Unmodified `kv_shard.sv` + `reciprocal/kv_root.sv` + `tb.sv`)

All 6 schedules were verified in Verilator 5.050 across all 3 real SmolLM2-135M 4K cases (`operations`, `inventory +STRESS`, `operations_stress +STRESS`) with **576/576 bit-exact Q24 outputs** per case (1,728/1,728 total per schedule):

| Schedule | Window / Policy | DRAM cyc | GB/s | `last_cold` | `done1` | `operations` cyc | `inventory` cyc | Max Staged | Delta vs Base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_page4k_w8` | w=8, RR, serial | 190,167 | 12.132 | 119,239 | 119,288 | 127,011 (254.02 µs) | 127,587 | 106,368 B | 0 |
| `opt1_page4k_bg_phase_w8` | w=8, RR, serial (SW only) | 187,852 | 12.281 | 117,792 | 117,823 | 125,546 (251.09 µs) | 126,131 | 127,680 B | **-1,465** (-1.15%) |
| `opt2_staggered64B_w8` | w=8, RR, serial (SW only) | 187,130 | 12.329 | 117,341 | 117,380 | 125,103 (250.21 µs) | 125,689 | 127,936 B | **-1,908** (-1.50%) |
| `opt3_staggered64B_w8_sharedpool` | w=8, shared pool, serial | 187,083 | 12.332 | 117,311 | 117,330 | 125,053 (250.11 µs) | 125,637 | 128,000 B | **-1,958** (-1.54%) |
| `opt4_staggered256B_w16` | w=16, RR, serial | 187,084 | 12.332 | 117,312 | 117,340 | 125,063 (250.13 µs) | 125,650 | 128,000 B | **-1,948** (-1.53%) |
| `opt5_prefetch_overlap_w8` | w=8, shared + causal overlap | 187,096 | 12.331 | **116,887** | **116,965** | **124,688** (249.38 µs) | **125,273** | 137,728 B | **-2,323** (-1.83%) |

## Reduced KV Bytes Sweep (Guidance for `kv-quant` & `rtl-opt`)

Using `staggered_row8k_64B` (2 shards, w=8) and `page4k_bg_phase` (4 shards, w=16) under the exact same DDR4-1600K x64 Ramulator model (including 7.5 MiB warm SRAM capacity expansion = 262,144 B/layer):

| KV Bytes/Tok | Warm Tok | Cold Reads | 2-Shard DRAM (GB/s) | DRAM RTL cyc | 2-Shard RTL (`FILL+CMP`) | 4-Shard RTL | Bottleneck (2-Shard) | Fair Speedup vs Quant Central |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 768 B (FP16) | 341 | 45,060 | 187,130 (12.33) | 117,341 | 61,470 | 30,750 | **DRAM** | 3.08x |
| 448 B (INT8+meta) | 585 | 24,577 | 102,157 (12.32) | 64,193 | 51,225 | 25,625 | **DRAM** | 3.07x |
| 384 B (INT8) | 682 | 20,484 | 85,085 (12.33) | 53,515 | 49,176 | 24,600 | **DRAM** (8.8% margin) | 3.07x |
| 256 B (Mixed/INT4+meta) | 1,024 | 12,288 | 51,099 (12.31) | 32,257 | 45,078 | 22,550 | **SHARD_RTL** (4s unlocks DRAM) | 2.19x (2s) / **3.04x** (4s) |
| 192 B (INT4) | 1,365 | 8,193 | 34,013 (12.33) | 21,571 | 43,029 | 21,525 | **SHARD_RTL** (2.0x wall) | 1.53x (2s) / **3.02x** (4s) |

## Files & Reproduction

- `replay_sched.cpp`: Parameterized Ramulator 2.1 replay supporting `serial_before`, `overlap_start`, `overlap_at_614` (causal), and `rr`/`bg_aware`/`shared_pool`/`shard1_first` issue policies.
- `sweep_sched.py`: 105-run FP16 layout, window (8/16/32), shard (2/4/8), issue policy, and append overlap sweep.
- `sweep_quant_kv.py`: 36-run reduced-KV-bytes sweep (`768/448/384/256/192 B/tok`, fixed 341 warm vs expanded 7.5 MiB warm SRAM).
- `verify_rtl_schedules.py`: End-to-end Ramulator + Verilator (`reciprocal/kv_root.sv`) bit-exact verification across all 6 schedules and 3 SmolLM2 4K cases.
- `results.json`, `sweep_fp16.json`: Complete machine-readable results.

```sh
RAMULATOR=/private/tmp/nmc-kv-bank.QpXsCp/ramulator2
BANK="/Users/Admin/Documents/学院/computer architecture/NMC_kv_bank_validation_20261207"
RTL="/Users/Admin/Documents/学院/computer architecture/NMC_kv_attention_rtl_20261207"
SRC="/Users/Admin/Documents/学院/computer architecture/NMC_autoresearch_20261209/dram_sched"
OUT=/tmp/nmc_dram_sched
PY=/tmp/smollm2-multilayer.KfKnRG/venv/bin/python

clang++ -std=c++20 -O2 -I"$RAMULATOR/src" -I"$RAMULATOR/ext/fmt/include" \
  "$SRC/replay_sched.cpp" -L"$RAMULATOR" -lramulator -Wl,-rpath,"$RAMULATOR" -o "$OUT/replay_sched"
"$PY" "$SRC/verify_rtl_schedules.py" --replay "$OUT/replay_sched" --config "$BANK/ddr4_config.json" \
  --sim "$OUT/reciprocal_sim" --fixtures-root /private/tmp/nmc-kv-attn-rtl.afASMY \
  --evidence-dir "$RTL/reciprocal/evidence" --work "$OUT/rtl_verified" --out "$OUT/rtl_verified.json"
```
