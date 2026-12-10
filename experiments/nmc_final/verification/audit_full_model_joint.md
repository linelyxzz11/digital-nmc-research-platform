# Audit: `full-model` Phase 3 Joint 30-Layer Accuracy & Linear Overhead (`full_model/joint_eval/`)

**Verifier**: `verifier`  
**Audited Artifacts**: `NMC_autoresearch_20261209/full_model/joint_eval/{analyze_linear_overhead.py,eval_joint.py,joint_accuracy.json,linear_overhead_analysis.json,results.json,README.md}`

**Verdict**: **PASS (100% reproduced)**

## 1. Independent Linear Non-Weight Overhead Audit (`NMC_ffn_stream_20261207/results/combined_timing.csv`)
Directly parsed `combined_timing.csv` (25 phases) and `comparison.json`:
- `gate/up` input load cycles (phases 0–15): `[1711, 1, 1, ..., 1]` (already reuses input vector)
- `down_proj` input load cycles (phases 16–24): `[4531, 4531, 4531, 4531, 4531, 4531, 4531, 4531, 4531]` → 8 redundant reloads of the identical 1,536 B SwiGLU vector = **`36,248` cyc/L** (`2.175 ms`/30L).
- Extending existing `gate/up` input-reuse to `down_proj` and `QKV/O` cuts exposed non-weight overhead from `43,927` cyc/L (`2.636 ms` FFN, `3.514 ms` FFN+QKV/O) to `7,679` cyc/L (`0.461 ms` FFN) + `5,460` cyc/L (`0.328 ms` QKV/O) = **`0.788 ms`/30L** (`-77.6%`).
- Max band compute+readback (`1,757` cyc gate/up, `1,118` cyc down) stays 100% hidden behind bank-side DDR4 W4 prefetch (`2,529` / `2,248` cyc @ `12.30 GB/s`).

## 2. Independent 30-Layer Joint Accuracy Spot-Check (5 prompts, 1,139 tokens + 16-step greedy decode)
- **FP32 + FP16 KV ref**: `PPL = 2.8984` (exact match)
- **`w8_int8_kv`**: `PPL = 2.8997` (`+0.04%`), `KL = 0.004939`, `gen16 = 16/16 & 16/16` (exact match)
- **`w8_kivi_int4_kv`**: `PPL = 2.9410` (`+1.47%`), `KL = 0.046316`, `gen16 = 16/16 & 16/16` (exact match)
- Honest negative finding confirmed: uncalibrated RTN `w4asym64` degrades greedy match to `1/16` on `inventory`, properly motivating independent-calibration AWQ/mixed-W4 in Phase 3b.
