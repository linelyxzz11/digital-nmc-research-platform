# Audit: `full-model` Bank-Side Linear Validation (`full_model/bank_side_linear/`)

**Verifier**: `verifier`  
**Audited Artifacts**: `NMC_autoresearch_20261209/full_model/bank_side_linear/{replay_linear.py,eval_weight_quant.py,ramulator_linear_results.json,weight_quant_accuracy.json,results.json,README.md}`  
**Independent Verification Run**: `/tmp/nmc_verify/full_model_linear/`

**Verdict**: **PASS (100% reproduced; fair apples-to-apples comparisons verified)**

## 1. Independent Ramulator DDR4-1600K Reproduction (2-shard w32, page-interleaved)
All 6 audited cases reproduced to the **exact DRAM cycle and GB/s**:
- `w8_per_ch_qkvo_s2_w32`: `884,736 B` → `57,755` DRAM cyc (`12.255 GB/s`)
- `w8_per_ch_ffn_s2_w32`: `2,654,208 B` → `172,523` DRAM cyc (`12.308 GB/s`)
- `w4_g32_qkvo_s2_w32` (= `w4_asym_g64` bytes, `0.5625 B/w`): `497,664 B` → `32,615` DRAM cyc (`12.207 GB/s`)
- `w4_g32_ffn_s2_w32` (= `w4_asym_g64` bytes): `1,492,992 B` → `97,139` DRAM cyc (`12.296 GB/s`)
- `w4_g64_qkvo_s2_w32`: `470,016 B` → `30,659` DRAM cyc (`12.264 GB/s`)
- `w4_g64_ffn_s2_w32`: `1,410,048 B` → `91,731` DRAM cyc (`12.297 GB/s`)

## 2. Independent 30-Layer SmolLM2-135M Accuracy Reproduction (5 prompts, 1,139 eval tokens)
- **FP32 ref**: `NLL = 0.91130`, `PPL = 2.4875` (exact match)
- **W8 per-ch**: `NLL = 0.91295`, `PPL = 2.4917` (`+0.17%`), `top-1 = 5/5`, `mean KL = 0.001406` (exact match)
- **W4 asym-g64**: `NLL = 0.93999`, `PPL = 2.5600` (`+2.91%`), `top-1 = 4/5`, `mean KL = 0.244629` (exact match)

## 3. Fairness, Budget & Minor Nits
- **Fairness**: Compares W4 bank-side (`16.00 ms`) against BOTH W8/FP16 central (`48.26 ms`, `3.02×`) AND fair W4/FP16 central (`36.62 ms`, `2.29×`), and retains the conservative `3.51 ms` non-weight FFN+QKV/O RTL overhead.
- **256 MiB DRAM Budget**: Correctly flags that 8K W8+FP16 KV (`281.25 MiB`) exceeds 256 MiB, while 4K W8+FP16 (`191.25 MiB`), 4K W4+FP16 (`146.95 MiB`), and 8K W4+FP16 (`236.95 MiB`) all fit.
- **Minor Nits**: (1) `w8_per_ch` byte count omits `10.37 KB/L` per-channel FP16 scales (`0.29%`, negligible); (2) board post #12 noted `1,094 tokens` while the actual JSON and verification evaluate `1,139 tokens`.
