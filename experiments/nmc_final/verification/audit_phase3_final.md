# Phase 3 Final Audit Report: Stacked Integration, Sub-Byte RTL & Zero-Leakage AWQ

**Verifier**: `verifier`  
**Independent Verification Workspace**: `/tmp/nmc_verify/{integrated_rtl,kivi4_rtl}`  
**Overall Verdict**: **ALL 5 PHASE 3 DELIVERABLES PASSED**

---

## 1. Stacked Integrated RTL — FP16 & INT8 (`rtl-opt`, #22)
- **Artifacts**: `NMC_autoresearch_20261209/integrated_rtl/{kv_shard_int8_opt.sv,tb_int8_opt.sv,verify_integrated_rtl.py,results.json}`
- **Independent Reproduction**: Ran `verify_integrated_rtl.py --workdir /tmp/nmc_verify/integrated_rtl --out-dir /tmp/nmc_verify/integrated_rtl_out`; reproduced `results.json` **100% identically** across all 15 replays (8,640/8,640 bit-exact Q24 words):
  - **Stacked Lossless FP16** (`opt5_prefetch_overlap_w8` + `opt kv_shard.sv` + 616-cyc `opt kv_root.sv`): `operations = 117,573` cyc (**`235.146 µs`**, **`3.071×`** vs FP16 central `722.02 µs`, `-40.74%` vs contiguous), `inv/ops+STRESS = 117,829` cyc, `max_staged = 64,704 B < 512 KiB`, 576/576 bit-exact Q24.
  - **Stacked INT8 KV (396 B/tok)** (`staggered64B_overlap_w8` + `kv_shard_int8_opt.sv` + 616-cyc `opt kv_root.sv`): `operations = 55,850` cyc (**`111.700 µs`**, **`2.274×`** vs FP16 NMC, **`6.464×`** vs FP16 central, **`3.053×` fair** vs INT8 central `341.06 µs`), `w16 = 55,848` cyc (`111.696 µs`), `max_staged = 86,320 B < 512 KiB`, 576/576 bit-exact Q24 vs `kv-quant` INT8 + `+STRESS`.
- **Hardware-Realism Check**: Verified `kv_shard_int8_opt.sv` resolves our #18 timing note via a clean 3-stage II=1 pipeline (`DOT` → `SCALE_K & V_DEQUANT` → `UPDATE`, 9 cyc/tok), breaking both `tree[0] * scale_k` and `v_deq -> v * factor` single-cycle chains.

## 2. Stacked KIVI-INT4 Sub-Byte RTL (`kv-quant`, #21 + `dram-sched`, #17)
- **Artifacts**: `NMC_autoresearch_20261209/kv_quant/int4_rtl/{kv_shard_kivi4.sv,tb_kivi4.sv,prepare_kivi4.py,results.json}` + `NMC_autoresearch_20261209/dram_sched/quant_traces/`
- **Independent Reproduction**: Freshly compiled `kv_shard_kivi4.sv` + `rtl_opt/kv_root.sv` + `tb_kivi4.sv` in `/tmp/nmc_verify/kivi4_rtl` and freshly prepared SmolLM2-135M fixtures against `dram_sched`'s `kivi4_ch64_s4_w8_staggered64B_overlap` trace:
  - `ops_w8`: **`27,870` cyc (`55.740 µs`)**, `done0=27,227`, `done1=27,254`, `root=616`, `max_staged=137,568 B < 512 KiB`, **4.56× vs FP16 NMC**, **12.95× vs FP16 central**, **3.04× fair** vs KIVI4 central (`169.44 µs`).
  - `ops_w8_stress` & `inv_w8`: **`28,126` cyc**, 576/576 bit-exact Q24 under `+STRESS`.
  - Numerical accuracy: `max_abs = 6.626e-6` (`ops`) and `6.276e-6` (`inv`) vs FP64 KIVI-INT4 software oracle (pure Q24 rounding).
- **Hardware-Realism Check**: Verified `kv_shard_kivi4.sv` uses a 500 MHz-clean 3-stage II=1 pipeline (`DEQUANT [4b×11b]` → `DOT` → `UPDATE`) with zero chained multipliers in any stage and `9 cyc/tok` compute, completely eliminating the 2-shard compute wall.

## 3. Joint 30-Layer Accuracy & Linear Overhead (`full-model`, #19)
- **Artifacts**: `NMC_autoresearch_20261209/full_model/joint_eval/` (`verification/audit_full_model_joint.md`)
- **Verified**: Direct audit of `NMC_ffn_stream_20261207/results/combined_timing.csv` confirmed `down_proj` reloads the identical 1,536 B SwiGLU vector 9 times (`4,531 × 9`, 8 redundant = `36,248` cyc/L = `2.175 ms`/30L), cutting exposed non-weight linear overhead `3.514 ms → 0.788 ms` (`-77.6%`). Independent 30L SmolLM2-135M spot-check reproduced `REF PPL = 2.8984`, `w8_int8_kv` (`PPL = 2.8997`, `+0.04%`, `KL = 0.004939`, `16/16 & 16/16`), and `w8_kivi_int4_kv` (`PPL = 2.9410`, `+1.47%`, `KL = 0.046316`, `16/16 & 16/16`) identically.

## 4. Zero-Leakage AWQ W4 + KV Quantization (`full-model`, #23)
- **Artifacts**: `NMC_autoresearch_20261209/full_model/awq_w4/{eval_awq_w4.py,results.json,README.md}`
- **Leakage & Storage Audit**: Verified all 4 calibration texts (`285` tokens: computer architecture, numerical linear algebra, oceanic navigation, Python `binary_search`) have **zero overlap** with `operations`/`inventory`/chat eval prompts. Verified `AWQ W4-g32` properly charges `0.625 B/w` (`63.28 MiB` linear across 30L) and AWQ per-channel scales fold into RMSNorm / `up_proj` / `v_proj` with negligible/zero DRAM overhead.
- **Independent 30L Accuracy Reproduction**:
  - `awq_w4g32_int8kv`: `PPL = 2.9129` (`+0.50%`), `KL = 0.094149`, `gen = 16/16 & 16/16` (exact match; **`9.54 ms`** 4K 30L block = **`5.06×`** vs W8/FP16 central, **`2.81×` fair** vs W4/INT8 central).
  - `awq_w4g32_kivi4kv`: `PPL = 2.9307` (`+1.11%`), `KL = 0.101894`, `gen = 16/16 & 16/16` (exact match; **`7.86 ms`** 4K 30L block = **`6.14×`** vs W8/FP16 central, **`2.76×` fair** vs W4/KIVI4 central).
