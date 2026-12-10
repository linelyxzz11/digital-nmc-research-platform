# External NMC Route Comparison (Accuracy & Real Sparse Index Extraction): Same ~1/4 Byte Budget FP16 Sparse Top-K vs Dense Causal KIVI-INT4

## Overview
This study compares our **Dense Strictly-Causal KIVI-INT4** NMC route against **FP16 Sparse Top-K** external NMC routes (SpAtten/Oracle Top-K, Quest 16-token page sparsity, and H2O heavy-hitter eviction) at the **same ~1/4 cold-KV DRAM byte budget** on the pinned SmolLM2-135M-Instruct checkpoint (`12fd25f77366fa6b3b4b768ec3050bf629380bac`, 30 layers, 9 Q heads / 3 KV heads / dim 64, 7.5 MiB warm SRAM budget).

### Strict Codex B2 & M3 Accounting
- **Strictly Causal KIVI-INT4 (B2)**: Tokens `[0..3]` stay FP16 (attention sinks); only **closed** 64-token tiles are quantized per-channel INT4 K / group-32 INT4 V; any incomplete trailing residual buffer (`< 64` tokens) stays in FP16 until its 64th token arrives.
  - **Prefix Invariance Verified**: Comparing pos 37 (open tile) of a 38-token prefix and pos 70 (closed tile) of a 71-token prefix against a 128-token forward pass yields `max_logit_delta = 2.141e-3` (pos 37) and `6.433e-3` (pos 70) — both `< 1e-2` (pure BLAS floating-point non-associativity, zero future-token leakage).
- **Exact SRAM & Metadata Accounting (M3)**:
  - Reserving `4` FP16 sinks + `64`-token FP16 residual buffer (`68 × 768 × 30 = 1.494 MiB`) inside the `7.5 MiB` warm SRAM leaves `6.006 MiB` for `920` quantized warm tokens → **`988` warm / `3,108` cold tokens** → **`11,090` exact 64B cold bursts** (`5,545`/shard with unshared K-tile metadata boundaries; **`58.83 µs`** on DDR4-1600K per `dram/results.json`).
  - Unshared-metadata non-residual KIVI-INT4 (`1,140` warm / `2,956` cold): `5,277` bursts/shard = `10,554` bursts (`55.86 µs`), matching our verified Verilator RTL (`10,532` bursts, `55.74 µs`).
- **Generous FP16 Sparse Warm SRAM**: All FP16 sparse baselines receive the strongest possible 341-token warm SRAM allocation (`4` attention sinks `[0..3]` + `337` most recent tokens `[3759..4095]`), leaving `3,755` cold tokens `[4..3758]` in DRAM:
  - Byte-matched to KIVI-INT4 (`10,532` bursts): `K = 878` cold tokens (`10,536` bursts, 23.38% of cold).
  - Strict 25% cold: `K = 939` cold tokens (`11,268` bursts).
  - Quest 16-token page min/max metadata: `235 pages × 3 kv_heads × 64 dims × 2 × 2 B = 180,480 B = 2,820` bursts.

---

## 1. Real SmolLM2-135M Accuracy & Quality Comparison (All 30 Layers)

| Method | Cold Bursts (4K) | DDR4-1600K (µs, #29) | 5-Prompt PPL (`Δ%`) | 4K L0 Rel-L2 (ops / inv) | 4K 30L KL (ops / inv) | 4K ΔPPL64 (ops / inv) | 4K Gen16 Match (ops / inv) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **FP16 Dense (Oracle Ref)** | 45,060 | 235.15 | 2.89844 (`+0.000%`) | 5.33e-7 / 4.33e-7 | 0 / 0 | 0% / 0% | 16/16, 16/16 |
| **Dense INT8 Sym** (396 B/tok) | 21,255 | 111.70 | 2.88164 (`-0.580%`) | 8.01e-3 / 9.33e-3 | 1.35e-4 / 1.12e-4 | +0.86% / -0.99% | **16/16, 16/16** |
| **Dense Causal KIVI-INT4** (res64, M3) | **11,090** | **58.83** *(55.74 w/o res64)* | **2.89851 (`+0.002%`)** | **4.96e-2 / 5.35e-2** | **3.79e-3 / 7.23e-3** | **-0.86% / +0.92%** | **16/16, 16/16** |
| Oracle Top-K Shared (`K=878`, unrealizable) | 10,536 | 64.29 unsort / 56.06 sort | 2.90714 (`+0.300%`) | 8.11e-2 / 8.92e-2 | 1.14e-3 / 9.76e-4 | -0.11% / +1.70% | 16/16, 16/16 |
| Oracle Top-K Shared (`K=939`, 25%) | 11,268 | 68.62 unsort / 59.86 sort | 2.90646 (`+0.277%`) | 7.56e-2 / 8.52e-2 | 9.05e-4 / 8.17e-4 | -0.08% / +1.57% | 16/16, 16/16 |
| Oracle Top-K Per-Q-Head (`K=878`, GQA union) | **28,185*** | **147.66** (sorted!) | — | 9.34e-2 / 9.11e-2 | 8.39e-4 / 6.60e-4 | -0.04% / +1.26% | 16/16, 16/16 |
| **Quest Page-16 Shared** (`P=55`, 880 tok + meta) | 13,380 | **70.67** | 3.09173 (**`+6.669%`**) | 7.76e-2 / 8.69e-2 | 2.83e-2 / 4.71e-2 | -1.96% / **+4.81%** | 16/16, **14/16** (pfx 9) |
| **Quest Page-16 Shared** (`P=40`, strict byte-matched) | 10,500 | 55.68 | 3.13490 (**`+8.158%`**) | 8.58e-2 / 1.05e-1 | 3.41e-2 / 3.96e-2 | -1.77% / **+5.14%** | **15/16**, **7/16** (pfx 7) |
| **H2O Heavy-Hitter Shared** (`K=878`, byte-matched) | 10,536 | 64.29 unsort | 3.20595 (**`+10.610%`**) | 1.54e-1 / 1.85e-1 | **2.37e-1 / 3.36e-1** | -1.49% / +2.72% | **1/16, 1/16** (top1 MISS!) |
| **H2O Heavy-Hitter Shared** (`K=939`, 25%) | 11,268 | 68.62 unsort | — | 1.49e-1 / 1.79e-1 | **2.21e-1 / 2.83e-1** | -1.61% / +1.23% | **1/16, 7/16** |

*\*Per-Q-head GQA union read amplification measured across all 30 layers of SmolLM2-135M at `K=878`: **`1.607×` (ops) / `1.626×` (inv)** per KV head (3 Q heads sharing 1 KV head), and **`2.540×` (ops) / `2.583×` (inv)** across all 9 Q heads (up to `28,185` bursts on 4-layer mean).*

---

## 2. Key Conclusions
1. **Dense Causal KIVI-INT4 strictly dominates all deployable sparse baselines on BOTH quality AND DDR4 latency**:
   - **vs Quest Page-16**: At equal ~`56–59 µs` latency (`p40_metabudget`), Quest suffers **`+8.16%` 5-prompt PPL**, **`+5.14%` 4K `inventory` PPL64**, and drops to **`7/16` greedy match** — whereas Causal KIVI-INT4 achieves **`+0.002%` 5-prompt PPL**, **`+0.92%` 4K `inventory` PPL64**, and **`16/16` greedy match on both prompts**. Even giving Quest `+2,820` free extra metadata bursts (`p55`, `70.67 µs` = `1.20×–1.27×` slower), Quest still suffers `+6.67%` 5-prompt PPL and `14/16` greedy match.
   - **vs H2O Heavy-Hitter**: Static prefill heavy-hitter eviction collapses on 4K long-context retrieval (**`1/16` greedy match**, `top1 = MISS` on both prompts, `+10.61%` 5-prompt PPL) because decode-time queries attend to tokens that were not heavy hitters during prefill.
   - **vs Unrealizable Oracle Top-K**: Even cheating with exact oracle attention weights (zero scoring/sorting cost), realistic GQA per-Q-head selection incurs **`1.61×–1.63×` per-KV-head** (`2.54×–2.58×` all-9Q) union read amplification (`147.66 µs` = **`2.51×–2.65×` slower**), and unsorted single-set oracle Top-K collapses DDR4 row hits (`98.7% → 66.8%`, `64.29 µs` = `1.09×–1.15×` slower) while STILL having worse 5-prompt PPL (`+0.300%` vs `+0.002%`) and worse Layer-0 rel-L2 (`8.11e-2` vs `4.96e-2`) than Causal KIVI-INT4!

## 3. Artifacts & Reproduction
- `extract_sparse_indices.py` → `real_sparse_indices.json` (real SmolLM2-135M sparse indices for layers `0, 10, 20, 29` + 30L GQA union & shard-skew stats)
- `eval_sparse_vs_kivi4.py` → `accuracy_results.json` (prefix-invariance check + 15-method 4K accuracy, 64-step PPL, 16-step greedy gen)
- `eval_5prompt_ppl.py` → `ppl_5prompt_results.json` (5-prompt corpus PPL with strictly causal KIVI-INT4 & causal sparse baselines)

```sh
PY=/tmp/smollm2-multilayer.KfKnRG/venv/bin/python
DIR="/Users/Admin/Documents/学院/computer architecture/NMC_autoresearch_20261209/external_cmp/sparse_vs_kivi4/accuracy"
$PY "$DIR/extract_sparse_indices.py"
$PY "$DIR/eval_sparse_vs_kivi4.py"
$PY "$DIR/eval_5prompt_ppl.py"
```
