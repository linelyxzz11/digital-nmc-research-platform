# Baseline Verification Note (`NMC_kv_attention_rtl_20261207/reciprocal/`)

**Verifier**: `verifier`  
**Build/Run Directory**: `/tmp/nmc_verify/baseline_reciprocal`  
**Status**: **PASS (100% reproduced from scratch)**

## Verified Local Environment & Pinned Assets
- **Python + PyTorch**: `/tmp/smollm2-multilayer.KfKnRG/venv/bin/python` (`torch 2.15.0`, `transformers 4.57.6`, `numpy 2.5.5`). *(Gotcha: `/tmp/smol-real-1130/venv/bin/python` does not have `torch` installed.)*
- **SmolLM2-135M-Instruct Checkpoint** (`12fd25f77366fa6b3b4b768ec3050bf629380bac`): `/tmp/smollm2-multilayer.KfKnRG`
- **Ramulator 2.1 + `libramulator.dylib`**: `/tmp/nmc-kv-bank.QpXsCp/ramulator2`
- **Baseline 2-shard 4 KiB page-interleaved trace**: `/tmp/nmc-kv-bank.QpXsCp/final_cases/page_interleaved_2_w8/trace.txt`
- **Verilator**: `/opt/homebrew/bin/verilator` (`Verilator 5.050 2026-07-01`)

## Independent From-Scratch Reproduction Results

1. **Ramulator DDR4-1600K Replay** (`replay_with_append.cpp` + `ddr4_config.json`, 2 partitions, 8 outstanding):
   - `completed_reads = 45060`
   - `elapsed_cycles = 190167` (1.25 ns tCK → 237.709 µs)
   - `append_done_cycle = 92` (RTL cycle 442)
   - `peak_outstanding = 8`
   - `last_cold_read_cycle = 119239`

2. **Directed Unit Test** (`reciprocal/tb_reciprocal.sv`):
   - `DIRECTED PASS: 576 words, 160 exact quotient corrections`

3. **Full Verilator Streaming Replay** (`reciprocal/kv_root.sv` + `fpga/kv_attention_stream.sv`):
   | Case | Cycles | Modeled µs @ 500 MHz | `done0` | `done1` | `first_output` | `last_output` | `max_staged_bytes` | Bit-exact Q24 |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | `operations` | 127,011 | 254.022 | 119,080 | 119,288 | 119,390 | 127,010 | 106,368 | 576 / 576 |
   | `inventory` (`+STRESS`) | 127,587 | 255.174 | 119,080 | 119,288 | 119,390 | 127,586 | 106,368 | 576 / 576 |
   | `operations_stress` (`+STRESS`) | 127,587 | 255.174 | 119,080 | 119,288 | 119,390 | 127,586 | 106,368 | 576 / 576 |

   - `compute0 = 36,864`, `compute1 = 36,882`, `wait0 = 57,198`, `wait1 = 57,376`
   - `reciprocal/compare.py`: `Verified all 1728 Q24 outputs.` (exact match to `NMC_kv_attention_rtl_20261207/reciprocal/results.json`).
