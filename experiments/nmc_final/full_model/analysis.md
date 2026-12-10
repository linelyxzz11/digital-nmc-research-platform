# SmolLM2-135M-Instruct End-to-End NMC Decode Analysis & Optimization Roadmap

> **Scope & Provenance**: All baseline anchors come directly from verified RTL (Verilator), DRAM (Ramulator 2.1 DDR4-1600K x64), and real-checkpoint (`HuggingFaceTB/SmolLM2-135M-Instruct`, rev `12fd25f77366fa6b3b4b768ec3050bf629380bac`) measurements in this workspace. Machine-readable numbers are in [`model.json`](model.json).

## 1. Workspace Survey & Verified Hardware Anchors

| Subsystem | Source Artifact | Verified Measurement (per layer @ 500 MHz) | 30-Layer Total | Bottleneck |
|---|---|---:|---:|---|
| **KV Attention (NMC, current best)** | `NMC_kv_attention_rtl_20261207/reciprocal/results.json` | **127,011 cyc** (`254.022 µs`) @ 4K FP16 (`done1=119,288`, `root=7,723`) | **7.621 ms** | DDR4-1600K (`12.12 / 12.8 GB/s` = 94.7% peak) |
| **KV Attention (Centralized, 4 GB/s)** | `NMC_kv_attention_20261207/timing.csv` | **361,008 cyc** (`722.016 µs`) @ 4K FP16 (7.5 MiB SRAM warm = 341 tok) | **21.660 ms** | 4 GB/s host-facing link (`2.88 MB/L` cold KV) |
| **KV Bank DDR4-1600K Sweep** | `NMC_kv_bank_validation_20261207/sweep.csv` | `12.12 GB/s` (2-shard w8) → `12.34 GB/s` (4-shard w32, page-interleaved) | — | 94.7%–96.4% of 12.8 GB/s channel peak |
| **FFN (NMC, current best RTL)** | `NMC_ffn_feeder_20261207/comparison.json` | **413,279 cyc** (`826.558 µs`), W8 (`2.654 MB/L`), local ingress + ping-pong + overlapped source | **24.797 ms** | 4 GB/s shared source (`331,776 cyc` floor) |
| **FFN (Centralized ideal, B=1)** | `NMC_strong_baseline_20261207/ffn_weight_reuse.json` | **332,544 cyc** (`665.088 µs`), direct 4 GB/s DMA + 128 MACs | **19.953 ms** | 4 GB/s shared link |
| **QKV/O Projections (W8)** | `smollm2_projection/results.json` + `NMC_ffn_feeder_20261207` | `884,736 B/L` (8 bands of `192×576`, exact 1/3 of FFN): `137,760 cyc` NMC / `110,848 cyc` central | **8.266 ms** NMC / **6.651 ms** central | 4 GB/s weight streaming |
| **CPU W8A8 Baseline (Arm host)** | `NMC_auto_research_20261207/cpu_baseline/results.json` | Full 30L decode p50: `21.55 ms` (37 tok), `28.79 ms` (225 tok), `35.15 ms` (573 tok) | — | Host unified memory + Arm dotprod |

**Model & Hardware Envelope**:
- **SmolLM2-135M**: `L=30`, `d=576`, `H_q=9`, `H_kv=3` (GQA 3:1), `d_h=64`, `d_ff=1536`, `V=49,152`.
- **Weights (W8)**: QKV+O = `25.31 MiB`, FFN = `75.94 MiB` (Transformer linear total = `101.25 MiB`), `lm_head` = `27.00 MiB`.
- **SRAM / DRAM / Link**: `8 MiB` SRAM (`7.5 MiB` persistent KV = `341` FP16 tok/layer + `0.5 MiB` scratch), `256 MiB` DRAM budget (1× DDR4-1600K x64, `12.8 GB/s` peak), `4 GB/s` host link (`8 B/cyc` @ 500 MHz), `128 MACs/cyc`.

---

## 2. End-to-End 30-Layer Single-Token Decode Latency Breakdown (512 → 8K)

All times are in **ms per decoded token** across all **30 layers** at 500 MHz.
- **Centralized Baseline**: All linear weights (`101.25 MiB`) and cold KV stream across the `4 GB/s` host-facing link with ideal DMA/MAC overlap.
- **NMC Current (Split)**: Verified bank-side DDR4 KV Attention (`12.12 GB/s`), while FFN (`24.80 ms`) and QKV/O (`8.27 ms`) still stream weights over the `4 GB/s` shared source.
- **NMC Unified Bank-Side (W8/FP16)**: Places W8 QKV/O + FFN weights (`101.25 MiB`) in the **same 12.12 GB/s bank-side DDR4** as the KV cache (`90 MiB` at 4K → total `191.25 MiB < 256 MiB` DRAM budget!).

| Context `S` | 30L FP16 KV (MiB) | Central QKV/O + FFN (ms) | Central Attn (ms) | **Central 30L Block (ms)** | Attn Share (%) | NMC Attn (ms) | Attn Speedup | **NMC Current Split (ms)** | Split Speedup | **NMC Unified Bank-Side W8 (ms)** | Unified Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **512** | 11.25 | 26.60 | 1.02 | **27.62** | 3.7% | 0.95* | 1.07× | **34.02** | 0.81× | **13.23** | **2.09×** |
| **1,024** | 22.50 | 26.60 | 3.97 | **30.57** | 13.0% | 1.79 | 2.21× | **34.85** | 0.88× | **14.07** | **2.17×** |
| **2,048** | 45.00 | 26.60 | 9.86 | **36.47** | 27.0% | 3.74 | 2.64× | **36.80** | 0.99× | **16.02** | **2.28×** |
| **4,096** | 90.00 | 26.60 | 21.66 | **48.26** | 44.9% | **7.62** | **2.84×** | **40.68** | **1.19×** | **19.90** | **2.43×** |
| **8,192** | 180.00 | 26.60 | 45.25 | **71.86** | 63.0% | 15.42 | 2.93× | **48.48** | **1.48×** | **27.70** | **2.59×** |

*\*At `S=512` (`171` cold tok/L), NMC attention is **shard compute+fill bound** (`7,710 cyc` vs `5,420 cyc` DRAM), not DRAM-bound.*

> **Host & `lm_head` Accounting**: Adding non-linear host ops (`RMSNorm + RoPE + SwiGLU + residual ≈ 0.50 ms`) and `lm_head` (`28.31 MB` W8 = `7.08 ms` @ 4 GB/s host link, or `2.34 ms` @ 12.12 GB/s bank-side DDR4) brings 4K full-token TPOT to **55.84 ms** (Centralized) vs **48.26 ms** (NMC Current Split) vs **22.73 ms** (NMC Unified Bank-Side W8).

### Key Architectural Takeaways from the Full-Model Breakdown
1. **Attention dominates at long context, but FFN dominates current NMC**: In the centralized baseline, Attention grows from **3.7%** (512) to **44.9%** (4K) and **63.0%** (8K). In the current split NMC design, because Attention is already 2.84× faster (`7.62 ms`), **FFN (`24.80 ms`) + QKV/O (`8.27 ms`) account for 81.3% of 4K block latency** and cause current split NMC to lose to centralized at `S ≤ 2K`!
2. **Unified Bank-Side NMC resolves the FFN wall**: Storing W8 linear weights (`101.25 MiB`) in bank-side DDR4 alongside the 4K KV cache (`90 MiB`) fits inside the `256 MiB` DRAM budget (`191.25 MiB` total) and cuts 4K 30L block latency from `40.68 ms` → **`19.90 ms`** (**2.43×** vs centralized).

---

## 3. Exact 4K Attention Bottleneck & Quantization × RTL Interaction

Dissecting the verified 4K FP16 RTL (`127,011` cycles/layer):
- `startup + append`: **442 cyc** (`384` link ingress + `58` DRAM append wait)
- `shard_done` (`done1`): **119,288 cyc** (`last_cold_read = 119,239`, tail = `49 cyc`). Internally, `kv_shard.sv` spends `2,049 × (12 FILL + 18 DOT/UPDATE) = 61,470` active cycles + `57,376` DRAM-stall cycles (`wait1`).
- `kv_root` (`reciprocal/kv_root.sv`): **7,723 cyc** = `9 heads × (1 HEAD + 89 RECIP + 64 lanes × 12 cyc/lane) + 1`.

Running our calibrated cycle model across KV precision, DRAM bandwidth, and RTL improvements reveals a **critical bottleneck handoff** between `kv-quant` and `rtl-opt`:

| 4K Attention Variant (per layer / 30L) | Cold DRAM Reads | DRAM Finish (cyc) | Shard Work (cyc) | Root (cyc) | Total (cyc/L) | **30L Time (ms)** | Bottleneck | vs FP16 NMC | vs Same-Prec Central |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **FP16 Current RTL** (verified) | 45,060 | 119,239 | 61,912 | 7,723 | **127,011** | **7.621** | DRAM | 1.00× | 2.84× |
| FP16 + Root opt (`~800 cyc`) | 45,060 | 119,239 | 61,912 | 800 | **120,088** | **7.205** | DRAM | 1.06× | 3.01× |
| FP16 + DRAM best (`12.34 GB/s`) | 45,060 | 117,314 | 61,912 | 7,723 | **125,086** | **7.505** | DRAM | 1.02× | 2.89× |
| FP16 + DRAM peak (`12.80 GB/s`) | 45,060 | 113,092 | 61,912 | 7,723 | **120,864** | **7.252** | DRAM | 1.05× | 2.99× |
| **INT8 KV** (384 B/tok, 682 warm) + cur RTL | 20,484 | 54,544 | 49,618 | 7,723 | **62,316** | **3.739** | DRAM (tight!) | **2.04×** | 2.64× |
| **INT8 KV + Root opt** (`~800 cyc`) | 20,484 | 54,544 | 49,618 | 800 | **55,393** | **3.324** | DRAM (9% margin) | **2.29×** | **2.97×** |
| **INT4 KV** (192 B/tok, 1,365 warm) + cur RTL | 8,193 | 22,081 | **43,471** | 7,723 | **51,194** | **3.072** | **Shard Compute+Fill!** | 2.48× | 1.29× |
| **INT4 KV + Root + FILL overlap** (`18 cyc/tok`) | 8,193 | 22,081 | **37,324** | 800 | **38,124** | **2.287** | **Shard Compute!** | 3.33× | 1.73× |
| **INT4 KV + Root + Overlap + 2× Shard Compute** | 8,193 | 22,081 | 18,883 | 800 | **22,930** | **1.376** | DRAM | **5.54×** | **2.88×** |

---

## 4. Ranked Optimization Opportunities (by Quantified End-to-End Gain at 4K)

| Rank | Optimization Lever | Target | 4K 30L Savings | E2E / Attn Impact | Actionable Guidance |
|---:|---|---|---:|---|---|
| **1** | **Unified Bank-Side Linear Weights** (FFN + QKV/O on 12.12 GB/s DDR4 instead of 4 GB/s link) | FFN + QKV/O | **−20.79 ms** | **2.04×** E2E block (`40.68 → 19.90 ms`) | Eliminates the 4 GB/s host-link wall for `101.25 MiB` of W8 weights; fits in 256 MiB DRAM alongside 4K KV (`191.25 MiB`). |
| **2** | **In-Memory KV Quantization (INT8 / INT4) + Warm SRAM Expansion** | KV Attention | **−4.30 ms** (INT8) to **−6.25 ms** (INT4+RTL) | **2.29×–5.54×** Attn (**2.88×–2.97×** fair vs quantized central); scales linearly to **−8.8 to −12.5 ms** at 8K | **`kv-quant`**: Prioritize INT8 (2.20× fewer cold reads, 682 warm tok) and INT4/mixed K8V4 (5.50× fewer cold reads, 1,365 warm tok). Ensure dequant fits in ≤2 cyc/tok or overlaps `FILL`! |
| **3** | **W4 Weight Quantization for FFN & QKV/O** (group-32 FP16 scales = 0.5625 B/w) | FFN + QKV/O | **−3.83 ms** (bank-side) / **−11.6 ms** (4 GB/s link) | **1.24×** additional E2E block on bank-side | Halves linear DRAM traffic (`101.25 → 56.95 MiB`), also allowing 8K FP16/INT8 KV + all weights + `lm_head` to fit comfortably in 256 MiB DRAM. |
| **4** | **Attention Root + Shard RTL Optimization** | KV Attention RTL | **−0.42 ms** (FP16 Root) + **−1.28 ms** (INT4 Shard unlock) | **1.06×** FP16 Attn; **critical enabler** for INT4 KV (**2.23×** unlock over unoptimized shard) | **`rtl-opt`**: Crushing Root (`7,723 → ~800 cyc`) gives immediate lossless gain on all precisions. Overlapping `FILL`/`DOT` (`30 → 18 cyc/tok`) gives INT8 dequant headroom; **2× shard compute (or 4 shards)** is required to unlock INT4 DRAM speed (`22,081 cyc`). |
| **5** | **Cross-Layer Pipelining & Host-Op Overlap** | Cross-layer | **−0.50 to −0.90 ms** | ~5–8% E2E on optimized stack | Overlap next-layer weight/KV prefetch with current-layer Root merge (`0.05–0.46 ms`) and host RMSNorm/RoPE/SwiGLU (`~0.50 ms`). |
| **6** | **DDR4-1600K Scheduling / Bank Layout Tuning (FP16)** | KV Attention DRAM | **−0.12 ms** (`12.34 GB/s`) to **−0.37 ms** (`12.8 GB/s` peak) | **1.02×–1.05×** FP16 Attn | **`dram-sched`**: Current 2-shard w8 page-interleaved layout is already at **94.7% of DDR4-1600K peak**. Highest ROI is validating **384 B / 192 B quantized KV burst layouts** (ensuring row-hit efficiency holds with 6-beat / 3-beat tokens) and hiding `442`-cycle append/Q startup. |

### Combined End-to-End 4K Roadmap (30-Layer Transformer Block)
- **Centralized Baseline (W8 linear + FP16 KV, 4 GB/s)**: `48.26 ms` (`1.00×`)
- **Current Split NMC (4 GB/s FFN/QKV + 12.12 GB/s FP16 Attn)**: `40.68 ms` (`1.19×`)
- **Unified Bank-Side NMC (W8 linear + FP16 KV)**: `19.90 ms` (`2.43×`)
- **Unified Bank-Side NMC + W4 linear + INT8 KV + Opt Root**: **`11.77 ms`** (**`4.10×`**)
- **Unified Bank-Side NMC + W4 linear + INT4 KV + Opt Root + 2× Shard Compute**: **`9.82 ms`** (**`4.92×`**)
