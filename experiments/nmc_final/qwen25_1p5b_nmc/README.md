# Qwen2.5-1.5B-Instruct Unified Bank-Side NMC Evaluation (11.4× Scale-Up)

This directory validates our **Unified Bank-Side NMC + Shared-Scale AWQ W4 + Strictly Causal KIVI-INT4** architecture directly on a flagship edge LLM — **`Qwen/Qwen2.5-1.5B-Instruct`** (`1.54B` parameters, `11.4×` larger than `SmolLM2-135M`, `L=28`, `d=1536`, `12Q:2KV` [6:1 GQA], `d_h=128`, `d_ff=8960`, `V=151,936`, tied embeddings).

All latency results come from a single continuous **28-layer + `lm_head` + host-ops Ramulator 2.1 DDR4-1600K x64** (`12.8 GB/s` peak, `tCK = 1.25 ns`) Unified Bank-Side simulation (`qwen_tpot_sim.cpp` / `tpot_results.json`), and all accuracy/causality metrics come from real PyTorch MPS execution (`eval_qwen_quant.py` / `quant_results.json`).

---

## 1. Unified NMC End-to-End Performance & Accuracy (4K Context, 1× DDR4-1600K)

Baseline Reference: **W8 + FP16 KV + W8 LM Head on 4 GB/s Centralized Host Link** = **`414.43 ms` (`2.41 tok/s`)**.
Software Reference: **FP16** 5-prompt PPL = **`1.4319`** (`1,988` scored tokens).
Causal Verification: Strictly Causal KIVI-INT4 suffix-substitution max logit delta = **`0.0`** (cuts at `37, 68, 70, 132`).

| Configuration (Unified Bank-Side NMC, 4K) | 28L Block | LM Head | Full TPOT | Throughput | Speedup vs W8+FP16 (4G) | Speedup vs Same-Prec (4G) | Row Hit | 4K DRAM | 5-Prompt PPL (Δ%) | 4K Gen-16 (ops / inv) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Centralized W8 + FP16 KV (4 GB/s) | 355.93 ms | 58.42 ms | **414.43 ms** | 2.41 tok/s | 1.00× | 1.00× | — | 1.548 GiB | 1.4319 (Ref) | 16/16 / 16/16 |
| Unified NMC W8 + FP16 KV (W8 LM Head) | 116.78 ms | 18.96 ms | **135.75 ms** | 7.37 tok/s | 3.05× | 3.05× | 97.96% | 1.548 GiB | 1.4319 (+0.00%) | 16/16 / 16/16 |
| Unified NMC W8 + INT8 KV (W8 LM Head) | 112.09 ms | 18.96 ms | **131.05 ms** | 7.63 tok/s | 3.16× | 3.05× | 97.93% | 1.495 GiB | 1.4496 (+1.24%) | 16/16 / 16/16 |
| Unified NMC AWQ W4-g32 + INT8 KV (W8 LM Head) | 72.22 ms | 18.96 ms | **91.18 ms** | 10.97 tok/s | 4.55× | 3.04× | 97.95% | 1.036 GiB | 1.4617 (+2.08%) | 16/16 / 16/16 |
| **Unified NMC AWQ W4-g32 + KIVI4 (W8 LM Head)** | **70.85 ms** | **18.96 ms** | **89.82 ms** | **11.13 tok/s** | **4.61×** | **3.02×** | **97.93%** | **1.013 GiB** | **1.4524 (+1.43%)** | **16/16 / 16/16** |
| **Unified NMC AWQ W4-g32 + KIVI4 (W4-g32 LM Head)** | **70.85 ms** | **11.84 ms** | **82.69 ms** | **12.09 tok/s** | **5.01×** | **3.01×** | **97.93%** | **0.931 GiB** | **1.4611 (+2.04%)** | **16/16 / 16/16** |
| **Unified NMC AWQ W4-g64 + KIVI4 (W4-g64 LM Head)** | **64.21 ms** | **10.65 ms** | **74.86 ms** | **13.36 tok/s** | **5.54×** | **3.00×** | **97.93%** | **0.841 GiB** | **1.4751 (+3.02%)** | **15/16 / 16/16** |
| Unified NMC AWQ W4-g32 + KIVI4 @ **8K** (W8 LM) | 73.60 ms | 18.96 ms | **92.57 ms** | 10.80 tok/s | — | 3.02× | 97.95% | 1.045 GiB | — | — |

*(Matched-group RTN W4-g32 + INT8 KV degrades to `PPL = 1.4845 (+3.67%)`, `KL = 0.1790`; Shared-Scale AWQ cuts KL by `43%–60%` down to `0.0710–0.1018`.)*

---

## 2. Cross-Scale Comparison: SmolLM2-135M vs. Qwen2.5-1.5B-Instruct

| Dimension | SmolLM2-135M (0.135B) | Qwen2.5-1.5B-Instruct (1.54B, **11.4×**) | Architectural Takeaway |
|---|---:|---:|---|
| GQA Geometry | 9Q : 3KV (3:1), `d_h=64` | 12Q : 2KV (**6:1**), `d_h=128` | Higher GQA keeps KV compact (`1.013 GiB` total @ 4K) |
| Centralized W8+FP16 (4 GB/s) | 55.58 ms (18.0 tok/s) | 414.43 ms (**2.41 tok/s**) | 4 GB/s bus makes 1.5B unusable interactively |
| Unified NMC AWQ W4-g32 + KIVI4 (W8 LM) | 9.75 ms (**102.6 tok/s**, 5.70×) | 89.82 ms (**11.13 tok/s**, 4.61×) | Same ~3.0× NMC topology gain + ~1.5–1.8× quant gain |
| Unified NMC AWQ W4-g32 + KIVI4 (W4 LM) | 8.88 ms (W4 LM degrades `inv_512` to `1/16`) | **82.69 ms (12.09 tok/s, 5.01×, 4K `16/16` & `16/16`!)** | **Larger 1.5B model tolerates W4 LM Head & W4-g64!** |
| Unified NMC AWQ W4-g64 + KIVI4 (W4 LM) | — | **74.86 ms (13.36 tok/s, 5.54×, `0.841 GiB`)** | Fits full 1.5B + 4K KV in **< 0.85 GiB** DRAM |
| DDR4-1600K Row-Hit Rate | 98.01% | **97.93%** | Staggered open-row scheduling scales identically |

---

## 3. Files & Reproduction
- `qwen_tpot_sim.cpp` & `run_qwen_tpot.py` → `tpot_results.json`
- `eval_qwen_quant.py` → `quant_results.json`
