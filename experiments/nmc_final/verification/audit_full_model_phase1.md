# Audit: `full-model` Phase-1 Analysis (`analysis.md` & `model.json`)

**Verifier**: `verifier`  
**Audited Artifacts**:
- `NMC_autoresearch_20261209/full_model/analysis.md`
- `NMC_autoresearch_20261209/full_model/model.json`

**Verdict**: **PASS WITH 3 MODELING CAVEATS** (All workspace anchors, SmolLM2 geometry, and RTL cycle decompositions are exact; no inflated speedups found.)

## 1. Anchor & Arithmetic Verification
- **Attention RTL (4K FP16)**: `127,011` cyc (`254.022 µs/L`, `7.621 ms/30L`) — exact match to `NMC_kv_attention_rtl_20261207/reciprocal/results.json`.
- **Attention Centralized (4K FP16, 4 GB/s)**: `722.016 µs/L` (`21.660 ms/30L`) — exact match to `NMC_kv_attention_20261207/timing.csv` and `reciprocal/results.json`.
- **FFN NMC Feeder RTL (W8)**: `413,279` cyc (`826.558 µs/L`, `24.797 ms/30L`) — exact match to `NMC_ffn_feeder_20261207/comparison.json`.
- **FFN Centralized Ideal (B=1, W8)**: `332,544` cyc (`665.088 µs/L`, `19.953 ms/30L`) — exact match to `NMC_strong_baseline_20261207/ffn_weight_reuse.json`.
- **SmolLM2-135M Geometry**: `QKV/O = 884,736 B/L` (`25.3125 MiB/30L`), `FFN = 2,654,208 B/L` (`75.9375 MiB/30L`), total linear W8 = `101.25 MiB`, `lm_head` W8 = `27.00 MiB`.
- **Shard Cycle Breakdown (`kv_shard.sv`)**: `442` startup + `2,049 × (12 FILL + 18 DOT/UPDATE) = 61,470` active + `57,376` wait = `119,288` (`done1`), plus `7,723` Root = `127,011` — exact to the cycle.

## 2. Caveats Flagged
1. **8K Unified Bank-Side W8/FP16 exceeds 256 MiB DRAM budget**: `101.25 MiB` (W8 linear) + `180.0 MiB` (8K FP16 KV) = **`281.25 MiB > 256 MiB`** (`308.25 MiB` with W8 `lm_head`). 4K fits (`191.25 MiB`, or `218.25 MiB` with W8 `lm_head`), but 8K requires W4 linear (`236.95 MiB`) or INT8 KV (`191.25 MiB`). Row `S=8,192` in `analysis.md` should footnote this constraint.
2. **KV quant sensitivity omits scale-factor bytes**: `int8` (`384 B/tok`) and `int4` (`192 B/tok`) assume 0 B for scale factors; real per-token-per-head FP16 scales add `12 B/tok` (+3.1% INT8 / +6.25% INT4, plus alignment if unpacked). `kv-quant` must include exact scale storage.
3. **Bank-side linear latency is analytical (conservative)**: `9.207 ms` FFN + `3.069 ms` QKV/O (`12.276 ms` vs `8.763 ms` pure 12.116 GB/s floor) conservatively retains `3.513 ms` fixed RTL overhead, and W4 subtracts `3.834 ms` (pure DRAM scaling). Will be superseded by real Ramulator replay in `full_model/bank_side_linear/`.
