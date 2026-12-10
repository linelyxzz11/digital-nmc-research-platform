# Codex Major M3 Resolution — Exact Causal Physical KIVI-INT4 Cache State Machine

This directory closes **Codex Round 2 Major M3** (`codex_review/review_round2.md`, §4 & §6 item 1) by replacing the hardcoded amortized dense KIVI-INT4 trace generator with a single unified **Causal Token-Addressed Physical KIVI-INT4 Cache State Machine** ([`causal_kivi4_cache.py`](causal_kivi4_cache.py)) that drives both **physical SRAM/DRAM accounting + Ramulator 2.1 DDR4-1600K replay** and **packed-state SmolLM2-135M causal numerical verification**.

---

## 1. Exact Per-Layer Warm SRAM Accounting Proof (Max = 918, NOT 920)

| Parameter | Exact Formula | Value |
|---|---|---:|
| Total chip warm SRAM | `7.5 MiB` across `30` SmolLM2-135M layers | `7,864,320 B` |
| Per-layer warm SRAM budget | `7,864,320 / 30` | **`262,144 B`** (`256 KiB`) |
| Reserved FP16 sinks (`0..3`) | `4 × 768 B` | `3,072 B` |
| Reserved FP16 residual buffer | `64 × 768 B` | `49,152 B` |
| Total reserved FP16 SRAM | `(4 + 64) × 768 B` | **`52,224 B`** |
| Remaining quantized warm budget | `262,144 − 52,224` | **`209,920 B`** |
| Per-token quantized data + V metadata | `192 B` (K+V INT4 nibbles) + `24 B` (V g32 FP16 scale/zp) | `216 B/token` |
| Whole K-tile metadata record | `3 KV heads × 64 ch × 2 params × 2 B` | `768 B/tile` (`12` bursts) |
| Full closed 64-token tile | `64 × 216 B + 768 B` | **`14,592 B`** (`228` bursts exact) |

Under whole `768 B` K-tile metadata records, any `W_q` quantized warm tokens require at least `ceil(W_q / 64)` K-tile metadata records:

| Candidate `W_q` | Min K-Tiles | Token Data + V Meta | K-Tile Meta | Quant SRAM Used | Total Layer SRAM | Slack / Overflow | Feasible? |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| `896` (whole-tile only) | `14` | `193,536 B` | `10,752 B` | `204,288 B` | `256,512 B` | `+5,632 B` | **Yes** |
| **`918` (proven max)** | **`15`** | **`198,288 B`** | **`11,520 B`** | **`209,808 B`** | **`262,032 B`** | **`+112 B`** | **Yes** |
| `919` | `15` | `198,504 B` | `11,520 B` | `210,024 B` | `262,248 B` | `−104 B` (overflow) | **No** |
| `920` (naive `floor(209920/228)`) | `15` | `198,720 B` | `11,520 B` | `210,240 B` | `262,464 B` | `−320 B` (overflow) | **No** |

---

## 2. Exact `T = 4,096` Witness Verification (Zero Empty-Slot Counting)

At `pos = 4095` (`4,096` live cached tokens `0..4095`), the causal state machine holds:
- **`4` FP16 sinks** (`0..3`)
- **`63` closed quantized tiles** (`0..62`, positions `4..4035` = `4,032` quantized tokens)
- **`60` live FP16 residual tokens** (`4036..4095`) and **`4` empty residual slots** (never counted as live tokens!)
- **Warm quantized SRAM (`918` tokens, `15` K-tiles, `262,032 B <= 262,144 B`, `112 B` slack)**:
  - Shard 0 warm: `1559..2047` (`489` tokens, K-tiles `24..31` = `8` tiles)
  - Shard 1 warm: `3607..4035` (`429` tokens, K-tiles `56..62` = `7` tiles)
- **Cold quantized DRAM (`3,114` tokens, `11,123` unique 64 B read bursts)**:
  - Shard 0 cold: `4..1558` (`1,555` tokens, K-tiles `0..24` = `25` tiles) → `300` K-meta + `584` V-meta + `4,665` K/V nibbles = **`5,549` bursts**
  - Shard 1 cold: `2048..3606` (`1,559` tokens, K-tiles `31..56` = `26` tiles) → `312` K-meta + `585` V-meta + `4,677` K/V nibbles = **`5,574` bursts**
  - Total cold read bursts: **`5,549 + 5,574 = 11,123` bursts** (exact match to Codex Round 2 witness).
  - Replaying this exact token-addressed 11,123-read trace with a 12-burst FP16 append (`overlap_at:615`, Bank 15) in Ramulator 2.1 DDR4-1600K reproduces **`46,220` DRAM cycles (`57.775 µs`)**, `98.65%` row hit rate — matching Codex Round 2's independent witness cycle-for-cycle.

---

## 3. Multi-Token Ramulator 2.1 DDR4-1600K Replay Across Two Tile Closures (`pos = 4030..4105`)

We stepped `CausalPhysicalKIVI4Cache` through **76 consecutive decode tokens (`pos = 4030..4105`)**, spanning two complete 64-token tile closures:
- **Closure 1 (`pos = 4035 → 4036`, Tile 62)**: cold reads jump `10,895 → 11,123` (`+228` bursts), `14,592 B` (`228` write bursts) flushed to DDR4 + `1,552` RTL cycles (`3.104 µs` @ 500 MHz) on-chip reduction/quant/pack.
- **Closure 2 (`pos = 4099 → 4100`, Tile 63)**: cold reads jump `11,123 → 11,351` (`+228` bursts), `14,592 B` (`228` write bursts) flushed to DDR4 + `1,552` RTL cycles on-chip reduction/quant/pack.

All 4 append/flush paths were replayed in Ramulator 2.1 DDR4-1600K (`w = 8`, `shared_pool`, `staggered_row8k_64B`, `tCK = 1.25 ns`). DRAM drain and 500 MHz attention engine latencies are reported separately:

| Append / Tile-Close Path | DRAM Drain p50 (µs) | DRAM Drain p95 (µs) | DRAM Drain p99 (µs, tile-close) | DRAM Drain max (µs, Tile 63) | Engine Attn-Only p50 / p99 (µs) | Engine Total Step p50 (µs) | Engine Total Step p95 (µs) | Engine Total Step p99 (µs, tile-close) | Engine Total Step max (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Path A (`serial_4bg`)**: SRAM FP16 residual (`0` W normal) + serial 228-burst 4-BG `(3,7,11,15)` flush | **57.679** | **58.819** | **61.111** | **61.966** | 58.952 / 60.092 | **58.952** | **60.092** | **61.201** | **62.056** |
| **Path A (`serial_bank15`)**: SRAM FP16 residual + serial 228-burst Bank-15 flush | 57.679 | 58.819 | 61.446 | 62.301 | 58.952 / 60.092 | 58.952 | 60.092 | 61.447 | 62.302 |
| **Path A (`overlap_4bg`)**: SRAM FP16 residual + overlapped 228-burst 4-BG flush | 57.679 | 58.819 | **58.830** | **58.861** | 58.952 / 60.092 | 58.952 | 60.092 | **61.099** | **61.954** |
| **Path B (`dram_fp16_append`)**: DRAM 12-beat FP16 append (`overlap_at:615`) + serial 228-burst 4-BG flush | **57.775** | **58.915** | **61.111** | **61.966** | 59.048 / 60.188 | **59.048** | **60.188** | **61.201** | **62.056** |

**Key findings:**
- **Tile-close p99 impact**: Under conservative serial post-attention flush (`path_a_serial_4bg`), tile-close adds **`+3.43 µs` DRAM drain** (`57.679 → 61.111 µs` p99, `61.966 µs` at Tile 63 close) and **`+3.104 µs` engine latency** (`58.952 → 62.056 µs` at `pos = 4099`). Striping the 228-burst flush across 4 spare bank-group banks `(3,7,11,15)` avoids Bank-15 row-boundary conflicts (`−0.335 µs` vs `serial_bank15`).
- **Overlapping tile-close writes (`path_a_overlap_4bg`)** hides almost the entire 228-burst DDR4 write behind cold reads (`p99 = 58.830 µs` DRAM drain), leaving only the on-chip `1,552`-cycle reduction/quant/pack overlapped with the `616`-cycle root merge (`+936` net RTL cycles = `+1.872 µs` engine step latency).
- **Path A vs Path B**: Keeping the 64-slot FP16 residual SRAM-resident (Path A) saves `0.096 µs` per non-closing step over DRAM-backed 12-beat FP16 append (Path B: `57.775 µs` vs `57.679 µs` p50 DRAM drain) while preserving identical tile-close p99.

---

## 4. Causal Suffix-Substitution Verification on Pinned SmolLM2-135M (Exact Packed State)

Using 30 instances of the **exact same `CausalPhysicalKIVI4Cache(store_tensors=True)`** (storing actual `float16` sinks, `float16` open residual buffer, packed `uint8` INT4 nibbles, and `float16` K-tile / V-token metadata, verified `14,592 B/tile` on every closed tile) on the pinned SmolLM2-135M checkpoint (`/tmp/smollm2-multilayer.KfKnRG`, `operations` prompt):

| Verification Test | Cut Position(s) | Tile State | Max Abs Logit Delta Over Unchanged Prefix | Mutated Next-Token Logit Delta | Result |
|---|---|---|---:|---:|:---:|
| 145-token suffix substitution | `37, 66` | Open tile | **`0.0`** | `23.6380` / `10.5511` | **PASS** |
| 145-token suffix substitution | `67` | Tile 0 close step (`67 → 68`) | **`0.0`** | `11.3809` | **PASS** |
| 145-token suffix substitution | `68, 70, 130` | Post-close / open tile | **`0.0`** | `16.0783` / `31.9430` / `12.0252` | **PASS** |
| 145-token suffix substitution | `131` | Tile 1 close step (`131 → 132`) | **`0.0`** | `22.6758` | **PASS** |
| 145-token suffix substitution | `132` | Post-close step | **`0.0`** | `13.3945` | **PASS** |
| 4K boundary (`4030..4039`) | `4035` (`4035 → 4036`) | Tile 62 close (`14,592 B`, `262,032 B` SRAM) | **`0.0`** (over `4030..4035`) | `25.0878` (at `4036`) | **PASS** |

---

## 5. Files & Reproduction

- [`causal_kivi4_cache.py`](causal_kivi4_cache.py): Unified Causal Token-Addressed Physical KIVI-INT4 Cache State Machine, SRAM proof, DDR4 trace generator, and 500 MHz engine latency model.
- [`replay_m3.cpp`](replay_m3.cpp): Ramulator 2.1 DDR4-1600K replayer supporting arbitrary read/write burst traces, `none`, `overlap_at:<N>`, and `serial_after:<D>` tile-close commit schedules.
- [`run_m3_validation.py`](run_m3_validation.py): Full validation driver producing [`results.json`](results.json).
- [`results.json`](results.json): Complete machine-readable SRAM proof, 76-token Ramulator replay metrics, and SmolLM2-135M causal verification results.

```bash
# Recompile Ramulator 2.1 replayer
clang++ -std=c++20 -O2 \
  -I/private/tmp/nmc-kv-bank.QpXsCp/ramulator2/src \
  -I/private/tmp/nmc-kv-bank.QpXsCp/ramulator2/ext/yaml-cpp/include \
  -L/private/tmp/nmc-kv-bank.QpXsCp/ramulator2 \
  -Wl,-rpath,/private/tmp/nmc-kv-bank.QpXsCp/ramulator2 \
  NMC_autoresearch_20261209/m3_causal_cache/replay_m3.cpp \
  -lramulator -o /tmp/nmc_m3_cache/replay_m3

# Run full M3 validation
/tmp/smollm2-multilayer.KfKnRG/venv/bin/python NMC_autoresearch_20261209/m3_causal_cache/run_m3_validation.py
```
