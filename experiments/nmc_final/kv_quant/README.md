# In-Memory KV Quantization for SmolLM2-135M-Instruct NMC Attention

## Overview
Current FP16 NMC attention (`NMC_kv_attention_rtl_20261207/reciprocal/results.json`) takes **127,011 cycles (254.022 µs @ 500 MHz)** and is **94.7% DDR4-1600K bandwidth-bound** (12.12 GB/s of 12.8 GB/s reading 2.884 MB across 45,060 cold 64B bursts per layer). Breaking past the ~115k-cycle FP16 DDR4 wall requires reducing DRAM KV bytes read per token.

This study designs, evaluates, and hardware-prototypes **in-memory KV quantization** executed inside the NMC shards on the pinned SmolLM2-135M-Instruct checkpoint (`12fd25f77366fa6b3b4b768ec3050bf629380bac`) at 4K context (`4,096` prefill + `1` decode = `4,097` positions, 30 layers, 9 Q heads / 3 KV heads / dim 64, 7.5 MiB warm KV SRAM budget, DDR4-1600K x64).

**Strict metadata accounting**: Every byte of scale/zero-point metadata is explicitly included in both the 7.5 MiB warm SRAM capacity calculation and the 64B Ramulator DDR4-1600K burst traces.

---

## 1. Accuracy–Speedup Pareto Frontier (Real SmolLM2-135M + Real Ramulator DDR4-1600K)

All accuracy numbers are measured on the pinned SmolLM2-135M-Instruct checkpoint across **all 30 layers simultaneously** on both 4K prompts (`operations` and `inventory`):
- **Layer-0**: max-abs and relative L2 error vs FP64 dense attention oracle.
- **30-Layer Decode**: next-token logit KL divergence `KL(P_fp16 || P_quant)`, top-1 match, 64-token teacher-forced perplexity delta (`ΔPPL64`), and 16-token greedy generation exact match (`Gen16`).
- **Timing**: Real Ramulator 2.1 DDR4-1600K x64 replays (with quantized append writes + 25-cycle `nCWL+nBL+nWR` guard), compared against FP16 NMC (`254.022 µs`), FP16 Centralized (`722.016 µs`), **and an equivalently-quantized 4 GB/s Centralized baseline** (`Q-Central`).

| Scheme (2 shards, page-interleaved) | B/tok (incl. meta) | Warm / Cold Bursts | DRAM (µs) | Bottleneck (64-lane) | NMC (µs, cur/opt Root) | vs FP16 NMC | Fair vs Q-Central | 30L KL (ops / inv) | ΔPPL64 (ops / inv) | Gen16 (ops / inv) |
|---|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| **FP16 Baseline** (w8) | 768 | 341 / 45,060 | 237.71 | DRAM | 254.02 / 240.52 | 1.00× | 2.84× (722.0 µs) | 0 / 0 | 0% / 0% | 16/16, 16/16 |
| **INT8 Sym FP16-scale** (w8) *(RTL verified)* | 396 | 661 / 21,255 | 113.76 | DRAM | **129.97** / 116.49 | **1.95×** | **2.62×** (341.1 µs) | 1.43e-4 / 7.32e-5 | +0.87% / -1.00% | **16/16, 16/16** |
| **INT8 Sym FP16-scale** (w16) *(RTL verified)* | 396 | 661 / 21,255 | 111.25 | DRAM | **127.46** / 113.98 | **1.99×** | **2.68×** (341.1 µs) | 1.43e-4 / 7.32e-5 | +0.87% / -1.00% | **16/16, 16/16** |
| **INT8 Sym E8M0 shift-only** (w16) | 390 | 672 / 20,866 | 109.03 | DRAM | 125.20 / 111.76 | 2.03× | 2.67× (334.8 µs) | 3.47e-4 / 1.49e-4 | +0.54% / +0.61% | **16/16, 16/16** |
| **Mixed K8sym / V4asym-g32 + 4 sinks** (w8) | 320 | 813 / 16,415 | 88.63 | DRAM* | 104.78 / 91.33 | 2.42× | 2.52× (263.6 µs) | 1.71e-3 / 1.26e-3 | +0.90% / -1.54% | **16/16, 16/16** |
| **Mixed K8sym / V4asym-g32 + 4 sinks** (w16) | 320 | 813 / 16,415 | 86.18 | DRAM* | 102.32 / 88.88 | 2.48× | 2.58× (263.6 µs) | 1.71e-3 / 1.26e-3 | +0.90% / -1.54% | **16/16, 16/16** |
| **INT4 Per-Tok g32 + 4 sinks** (w8) | 240 | 1,083 / 11,300 | 61.82 | **COMPUTE** | 89.85 / 76.40 | 2.83× | 2.02× (181.7 µs) | 8.91e-3 / 6.34e-3 | -1.43% / +0.08% | 15/16, **3/16** (degrades!) |
| **KIVI INT4 Ch64-K / g32-V + 4 sinks** (w16) | 228 | 1,140 / 10,532 | 55.59 | **COMPUTE** | 89.85 / 76.40 *(58.27 w/ 2× lanes)* | 2.83× *(4.36×)* | 1.89× *(2.91×)* (169.4 µs) | 2.80e-2 / 1.44e-2 | -0.61% / +0.76% | **16/16, 16/16** |

*\*Note on `K8sym/V4asym-g32` (`320 B/tok = exact 5 bursts/tok`): DRAM-bound (`43,418–44,645` cycles) only with 1-token ping-pong buffering (`36,882` compute cycles); without ping-pong, serial `FILL+COMPUTE = 47,127` cycles makes shard compute the bottleneck!*

### Key Architectural Takeaways
1. **Virtually lossless 2.0× jump (`INT8 Sym`, 396 B/tok)**: Cuts cold DRAM bursts 2.12× (`45,060 → 21,255`), expands warm SRAM 1.94× (`341 → 661` tokens), achieves `KL ≤ 1.43e-4` and `16/16` exact greedy generation match on both prompts, and retains **2.62×–2.99× fair speedup** over an equivalently-quantized INT8 centralized baseline.
2. **Shift-only zero-multiplier variant (`INT8 E8M0`, 390 B/tok)**: Power-of-2 1-byte scales eliminate all dequantization multipliers (pure barrel shift) with `KL ≤ 3.47e-4` and `16/16` generation match.
3. **Hardware sweet spot (`K8sym / V4asym-g32 + 4 FP16 sinks`, 320 B/tok)**: Fits in **exact 5 × 64B bursts per token** (`288 B` data + `32 B` metadata) with zero cross-token metadata unpacking, `KL ≤ 1.71e-3`, `16/16` generation match, and **2.48×–2.86×** speedup over FP16 NMC (**2.58×–2.97×** fair vs K8V4 Central).
4. **Why KIVI per-channel K is mandatory for INT4**: Per-token INT4 K (`k4asym_g32_v4asym_g32`) drops to **3/16** greedy generation match on `inventory` due to channel-wise RoPE/Key outliers. Switching K to KIVI-style per-channel INT4 over 64-token tiles (`k4asym_ch64_v4asym_g32`, 228 B/tok, 4.28× DRAM reduction) restores **16/16** exact match on both prompts!
5. **Compute wall crossover at INT4**: Once DRAM drops below `~37k` cycles (INT4: `28,117–31,232` cycles), the existing 64-lane shard (`36,882` compute cycles) becomes the new bottleneck, capping speedup at `2.83×` (`89.85 µs`). Doubling shard lane throughput to 128 narrow INT4/INT8 lanes (smaller silicon area than 64 FP16×FP16 multipliers) + optimized root unlocks **`58.27 µs` (`4.36×` vs FP16 NMC, `12.4×` vs FP16 Central, `2.91×` fair vs KIVI-INT4 Central)**.

---

## 2. Verilator End-to-End RTL Verification (`kv_shard_int8.sv`)

We implemented `kv_shard_int8.sv` (with **factored scalar `scale_k` multiplication** outside the 64-lane dot-product tree, **narrower `11b × 7b` QK lane multipliers**, and a **1-token ping-pong buffer** using 792 B vs FP16's 768 B single buffer) and simulated it end-to-end in Verilator 5.050 with the unmodified `NMC_kv_attention_rtl_20261207/reciprocal/kv_root.sv` and real Ramulator DDR4-1600K callbacks:

| Case | Cycles | Time @ 500 MHz | `done0` / `done1` | `compute0` / `wait0` | Max Staged (≤512 KiB) | vs FP64 Oracle (max / rel-L2) | vs INT8 SW Ref (max / rel-L2) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `operations` (w8) | **64,986** | **129.972 µs** | 57,046 / 57,263 | 36,864 / 18,402 | 125,424 B | 1.393e-3 / 8.039e-3 | 5.676e-6 / 1.105e-5 |
| `inventory +STRESS` (w8) | **65,564** | **131.128 µs** | 57,046 / 57,263 | 36,864 / 18,402 | 125,424 B | 1.445e-3 / 9.371e-3 | 5.321e-6 / 1.196e-5 |
| `operations_stress +STRESS` (w8) | **65,564** | **131.128 µs** | 57,046 / 57,263 | 36,864 / 18,402 | 125,424 B | **576/576 bit-exact** vs `operations` | 5.676e-6 / 1.105e-5 |
| `operations` (w16) | **63,732** | **127.464 µs** | 55,811 / 56,009 | 36,864 / 17,248 | 140,272 B | 1.393e-3 / 8.039e-3 | 5.676e-6 / 1.105e-5 |
| `inventory +STRESS` (w16) | **64,316** | **128.632 µs** | 55,811 / 56,009 | 36,864 / 17,248 | 140,272 B | 1.445e-3 / 9.371e-3 | 5.321e-6 / 1.196e-5 |

**Hardware timing note**: In `kv_shard_int8.sv`, the factored `tree[0] * scale_k` scalar multiply sits after the 6-level 64-lane adder tree; for strict 500 MHz timing closure, either (a) use `int8_po2_tok` (`E8M0` shift-only scale, zero extra multiplier, `KL ≤ 3.47e-4`), or (b) add a 1-cycle pipeline register between `tree[0]` and `scale_k` (which overlaps head `h` scaling with head `h+1` dot-product, or adds at most 18,432 cycles = 55,296 total compute cycles, still hidden under the 57,226-cycle DRAM drain).

---

## 3. Reproduction Commands

All builds and intermediate artifacts stay in `/tmp/nmc_kv_quant`:

```sh
PY=/tmp/smollm2-multilayer.KfKnRG/venv/bin/python
RAMULATOR=/tmp/nmc-kv-bank.QpXsCp/ramulator2
KV="/Users/Admin/Documents/学院/computer architecture/NMC_autoresearch_20261209/kv_quant"
RTL_REF="/Users/Admin/Documents/学院/computer architecture/NMC_kv_attention_rtl_20261207"

# 1. 30-layer accuracy sweep + 64-step PPL & 16-step greedy generation
$PY "$KV/eval_kv_quant.py" --out "$KV/accuracy_sweep.json"
$PY "$KV/eval_multistep_ppl.py" --out "$KV/multistep_ppl.json"

# 2. Compile & run Ramulator 2.1 DDR4-1600K quantized KV replays
mkdir -p /tmp/nmc_kv_quant
clang++ -std=c++20 -O2 -I"$RAMULATOR/src" -I"$RAMULATOR/ext/fmt/include" \
  "$KV/replay_quant.cpp" -L"$RAMULATOR" -lramulator -Wl,-rpath,"$RAMULATOR" \
  -o /tmp/nmc_kv_quant/replay_quant
$PY "$KV/run_ramulator_quant.py" --out "$KV/ramulator_quant.json"

# 3. Verilator end-to-end INT8 NMC RTL simulation (w8)
OUT=/tmp/nmc_kv_quant/rtl_int8
mkdir -p "$OUT"
$PY "$RTL_REF/make_exp.py" > "$OUT/exp_constants.svh"
verilator --binary --timing --unroll-count 128 -j 6 -I"$OUT" --top-module tb_int8 \
  --Mdir "$OUT/build" -o "$OUT/sim_int8" \
  "$RTL_REF/kv_math.sv" "$KV/kv_shard_int8.sv" "$RTL_REF/reciprocal/kv_root.sv" "$KV/tb_int8.sv"
$PY "$KV/prepare_int8.py" --ramulator-dir /tmp/nmc_kv_quant/ramulator_runs/int8_sym_tok_2s_w8 \
  --ramulator-json "$KV/ramulator_quant.json" --config-name int8_sym_tok_2s_w8 \
  --family operations --out "$OUT/operations"
$PY "$KV/prepare_int8.py" --ramulator-dir /tmp/nmc_kv_quant/ramulator_runs/int8_sym_tok_2s_w8 \
  --ramulator-json "$KV/ramulator_quant.json" --config-name int8_sym_tok_2s_w8 \
  --family inventory --out "$OUT/inventory"
cp -r "$OUT/operations" "$OUT/operations_stress"
"$OUT/sim_int8" "+CASE_DIR=$OUT/operations" > "$OUT/operations/rtl.log"
"$OUT/sim_int8" "+CASE_DIR=$OUT/inventory" +STRESS > "$OUT/inventory/rtl.log"
"$OUT/sim_int8" "+CASE_DIR=$OUT/operations_stress" +STRESS > "$OUT/operations_stress/rtl.log"
$PY "$KV/build_summary.py"
```
