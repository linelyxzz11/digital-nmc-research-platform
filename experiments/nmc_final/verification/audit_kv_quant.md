# Audit: `kv-quant` In-Memory KV Quantization & INT8 RTL

**Verifier**: `verifier`  
**Audited Artifacts**: `NMC_autoresearch_20261209/kv_quant/{kv_shard_int8.sv,tb_int8.sv,replay_quant.cpp,run_ramulator_quant.py,prepare_int8.py,eval_kv_quant.py,results.json,ramulator_quant.json,accuracy_sweep.json}`  
**Independent Verification Run**: `/tmp/nmc_verify/kv_quant/`

**Verdict**: **PASS (100% reproduced; 1 hardware-realism timing note on `kv_shard_int8.sv`)**

## 1. Independent Reproduction Results
1. **Ramulator DDR4-1600K Sweep**: All **13/13** quantized KV configurations (including packed FP16/E8M0 scale & zero-point bursts) reproduced to the **exact DRAM cycle**:
   - `fp16_baseline` (768 B/tok, 341 warm, 45,060 cold): `237.71 µs` (`12.14 GB/s`)
   - `int8_sym_tok_2s_w8` / `w16` (396 B/tok, 661 warm, 21,255 cold): `113.76 / 111.25 µs` (`11.97 / 12.24 GB/s`)
   - `k8v4_g32_s4_2s_w16` (320 B/tok, 813 warm, 16,415 cold): `86.18 µs` (`12.20 GB/s`)
   - `kivi4_ch64_s4_2s_w16` (228 B/tok, 1,140 warm, 10,532 cold): `55.59 µs` (`12.14 GB/s`)
2. **Verilator INT8 End-to-End RTL** (`kv_shard_int8.sv` + `reciprocal/kv_root.sv` + `tb_int8.sv`):
   - `ops_w8`: **`64,986` cyc** (`129.97 µs`), `done0=57,046`, `done1=57,263`, `max_staged=125,424 B`
   - `ops_w8_stress` & `inv_w8` (`+STRESS`): **`65,564` cyc** (`131.13 µs`), 576/576 bit-exact with `ops_w8`
   - `ops_w16`: **`63,732` cyc** (`127.46 µs`), `max_staged=140,272 B`, 576/576 bit-exact with `ops_w8`
   - Numerical accuracy vs INT8 SW oracle: `max_abs = 5.676e-6` (`operations`), `5.321e-6` (`inventory`); vs FP64 oracle: `1.393e-3` / `1.445e-3`.
3. **Real 30-Layer SmolLM2-135M Accuracy Spot-Check** (`operations`, 4K prefill + 30L decode):
   - `int8_sym_tok`: `KL = 1.431733e-4`, `top1 = True` (exact match to 7 sig figs)
   - `k8sym_v4asym_g32 (s=4)`: `KL = 1.713182e-3`, `top1 = True` (exact match)
   - `k4asym_ch64_v4asym_g32 (s=4)`: `KL = 2.799052e-2`, `top1 = True` (exact match)

## 2. Fairness & Hardware-Realism Audit
- **Strict Metadata & Fair Baseline Accounting**: All scale/zero-point bursts are explicitly accounted for in warm SRAM capacity (`661` / `813` / `1,140` warm tokens, not idealized `682`/`1,365`), cold DRAM bursts, `tb_int8.sv` burst consumption/staging (`max_staged = 125–140 KiB < 512 KiB`), and equivalently quantized 4 GB/s centralized baselines (`2.62×–2.99×` fair speedup).
- **Hardware-Realism Note (`kv_shard_int8.sv`)**:
  - In `DOT`, `scaled_dot_raw` multiplies the 64-input adder tree output `tree[0]` by `half_mantissa(scale_k_fp16)` in the **same cycle** as the 64-lane `q_mant * |k_i8|` multiply + 6-level adder tree.
  - In `UPDATE`, `v_prod = v_i8 * sv_mant` (8b×11b) feeds directly into `lhs * rhs` (`v * factor`, 25b×25b) in the **same cycle** (two multipliers in series when `replaces_max == 0`).
  - **Recommendation**: In Phase 3 integration, pipeline `v_prod` (pre-dequantize V during `DOT`) and add 1 pipeline stage for `scaled_dot_raw` for clean 500 MHz timing closure; since INT8 is DRAM-bound (`57k` DRAM cyc vs `37k` compute cyc), 1–2 extra pipeline stages add **0 cycles** to total latency.
