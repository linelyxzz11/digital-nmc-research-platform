# Audit: `rtl-opt` Lossless Root & Shard RTL Optimization

**Verifier**: `verifier`  
**Audited Artifacts**: `NMC_autoresearch_20261209/rtl_opt/{kv_root.sv,kv_shard.sv,kv_attention_stream.sv,tb_reciprocal.sv,tb_shard_scaling.sv,verify_rtl_opt.py,results.json}`  
**Independent Verification Run**: `/tmp/nmc_verify/rtl_opt` → `/tmp/nmc_verify/rtl_opt_out/results.json`

**Verdict**: **PASS (100% reproduced, bit-exact, hardware-realistic)**

## 1. Independent Reproduction Results
`verify_rtl_opt.py` was run from scratch into `/tmp/nmc_verify/rtl_opt` and its output `results.json` matched `NMC_autoresearch_20261209/rtl_opt/results.json` **100% identically** across every field:
- **Root-only (`opt kv_root.sv` + baseline `kv_shard.sv`)**:
  - `operations`: **`119,904` cyc** (`239.808 µs`, `3.011×` vs `722.016 µs` central), Root+delivery = **`616` cyc** (`12.54×` faster than `7,723`), `576/576` bit-exact Q24, all shard metrics unchanged (`done0=119,080`, `done1=119,288`).
  - `inventory +STRESS` & `operations_stress +STRESS`: **`120,159` cyc**, Root+delivery = **`871` cyc**, `576/576` bit-exact Q24 each.
- **Combined (`opt kv_root.sv` + `opt kv_shard.sv`)**:
  - `operations`: **`119,878` cyc** (`239.756 µs`, `3.011×` vs central, `39.58%` cumulative reduction vs `198,411` contiguous), `done0=119,072`, `done1=119,262`, Root+delivery = **`616` cyc**, `max_staged_bytes = 45,120 B` (`2.36×` lower than `106,368 B`, properly including `+1,536 B` for ping-pong buffers), `576/576` bit-exact Q24.
  - `inventory +STRESS` & `operations_stress +STRESS`: **`120,133` cyc**, `576/576` bit-exact Q24 each.
- **Directed & Protocol Tests**: `tb_reciprocal` PASS (`576/576`, `160` exact quotient corrections, `872` cyc w/ stalls); `fpga/tb_stream` PASS (`2/2` frames, `923` cyc root-only / `915` cyc combined); `tb_shard_scaling` PASS (`18,445–29,819` cyc across FP16/INT8/INT4).

## 2. Hardware-Realism & Correctness Audit
- **`rtl_opt/kv_root.sv`**: Clean 6-stage pipelined multiply-correct datapath using `32×33` / `32×32` partial products (no unrealistic 128-bit single-cycle multipliers), radix-4 (2-bit/cyc) restoring reciprocal skipping 24 zero MSBs (33 cyc/head, completely hidden behind the 64-cycle lane stream), and stall-stable `pipe_advance = !s5_valid || output_ready`.
- **`rtl_opt/kv_shard.sv`**: Ping-pong `2×768 B` buffers (`+768 B`/shard, accounted in `max_staged_bytes`) + dedicated `64 × (11×11)` FP16 mantissa `DOT` array running in parallel with the `64 × (64×25)` `UPDATE` array (`9` cyc/tok compute). Verified no ping-pong buffer hazard: `buf_full[upd_buf]` is cleared only on `upd_last_head` after `UPDATE` finishes reading `pos_buf[upd_buf]`, preventing `FILL` from overwriting an active buffer.
