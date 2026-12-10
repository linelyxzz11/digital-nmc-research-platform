# Audit: `dram-sched` DDR4-1600K Scheduling & Layout Optimization

**Verifier**: `verifier`  
**Audited Artifacts**: `NMC_autoresearch_20261209/dram_sched/{replay_sched.cpp,sweep_sched.py,verify_rtl_schedules.py,results.json,README.md}`  
**Independent Verification Run**: `/tmp/nmc_verify/dram_sched/` (freshly compiled `replay_sched` against pinned Ramulator 2.1 + freshly compiled `reciprocal_sim` + freshly generated SmolLM2 4K fixtures)

**Verdict**: **PASS (100% reproduced, bit-exact, causally sound)**

## 1. Independent Reproduction Results (All 6 RTL-Verified Schedules)
All 6 schedules reproduced to the **exact DRAM cycle and exact RTL cycle**, passing **576/576 bit-exact Q24 outputs** on `operations`, `inventory (+STRESS)`, and `operations_stress (+STRESS)` (1,728/1,728 words per schedule):

| Schedule | DRAM cyc | GB/s | `last_cold` | `done1` | `ops` cyc | `inv+STRESS` | `max_staged` (B) | Bit-exact |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline_page4k_w8` | 190,167 | 12.132 | 119,239 | 119,288 | 127,011 | 127,587 | 106,368 | 576/576 |
| `opt1_page4k_bg_phase_w8` | 187,852 | 12.281 | 117,792 | 117,823 | 125,546 | 126,131 | 127,680 | 576/576 |
| `opt2_staggered64B_w8` | 187,130 | 12.329 | 117,341 | 117,380 | 125,103 | 125,689 | 127,936 | 576/576 |
| `opt3_staggered64B_w8_sharedpool` | 187,083 | 12.332 | 117,311 | 117,330 | 125,053 | 125,637 | 128,000 | 576/576 |
| `opt4_staggered256B_w16` | 187,084 | 12.332 | 117,312 | 117,340 | 125,063 | 125,650 | 128,000 | 576/576 |
| `opt5_prefetch_overlap_w8` | 187,096 | 12.331 | 116,887 | 116,965 | 124,688 | 125,273 | 137,728 | 576/576 |

## 2. Causality, Timing & Constraint Audit
- **DDR4-1600K Parameters**: Uses unmodified `NMC_kv_bank_validation_20261207/ddr4_config.json`, 64B bursts, 45,060 distinct cold addresses verified unique, and 25-cycle `nCWL+nBL+nWR` write guard on all 12 append writes.
- **`opt5_prefetch_overlap_w8` Causality**: Verified in `replay_sched.cpp` and `tb.sv`:
  - Cold KV addresses depend only on sequence length, so issuing cold reads at cycle 0 while Q+append stream over the 4 GB/s link (cycles 0–384) is causally valid.
  - Append writes are gated until DRAM cycle 615 (`615 × 5/8 = 384.375` RTL cycles, strictly after host ingress completes), and `tb.sv` gates both shards until `conf[0] = 384` and gates token 4096 until `append_rtl`.
  - Staging peak (`137,728 B`) is strictly tracked by `tb.sv` from cycle 0 and stays well within the `524,288 B` (512 KiB) scratch budget.
- **Minor Distinction Noted**: `opt1`–`opt4` stay strictly within the 8 baseline banks `(0,4,8,12,1,5,9,13)` + Bank 13 append. `opt5` places the 12 append writes on Bank 15 (a 9th bank on the same physical 16-bank DDR4-1600K rank), which is physically valid on DDR4-1600K x64 and eliminates bank conflict with the 8 cold-KV banks.
