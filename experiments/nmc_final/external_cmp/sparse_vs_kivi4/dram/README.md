# External NMC Route Comparison: Real SmolLM2 Top-K Sparse FP16 vs Dense KIVI-INT4 (DDR4-1600K DRAM Analysis)

Controlled Ramulator 2.1 DDR4-1600K x64 (`7bead6cb7c4b03e095c6d4769ae3181a8e0bf6da`) comparison of **real SmolLM2-135M-Instruct 4K sparse FP16 KV access patterns** (`operations` and `inventory`, layers `0, 10, 20, 29`, exported in `../accuracy/real_sparse_indices.json`) against our **Dense Full-Context KIVI-INT4** under the **exact same** 2-shard DDR4-1600K channel, causal Q-ingress DRAM prefetch, Bank-15 append overlap, ping-pong shard, and 616-cycle Root.

## 1. Dense KIVI-INT4 References (100% Full-Context, 2 Shards, `staggered_row8k_64B` + Causal Overlap)

We report three KIVI-INT4 accounting points, including strict **Codex M3** unshared K-tile metadata boundaries and a **64-token FP16 causal residual buffer** inside the 7.5 MiB warm SRAM budget:

| KIVI-INT4 Reference | Warm / Cold Tok | Cold Bursts | Window | DRAM cyc | GB/s | Row Hit | Row Conf | Shard Tail | Est. 4K Attn @ 500 MHz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `verified_10532` (Verilator `27,870` cyc) | 1,140 / 2,956 | 10,532 | w=8 / w=16 | 43,584 / 43,580 | 12.372 / 12.374 | 98.69% | 0.78% | 4 | **55.75 µs** (`27,876` cyc) |
| `m3_noshare_10554` (unshared K-tile meta) | 1,140 / 2,956 | 10,554 | w=8 / w=16 | 43,672 / 43,668 | 12.373 / 12.374 | 98.69% | 0.78% | 4 | **55.86 µs** (`27,931` cyc) |
| `m3_causal_res64_11090` (64-tok FP16 residual + unshared meta) | 988 / 3,108 | 11,090 | w=8 / w=16 | 46,048 / 46,044 | 12.331 / 12.332 | 98.65% | 0.78% | 4 | **58.83 µs** (`29,416` cyc) |

## 2. Real SmolLM2-135M Sparse FP16 vs Dense KIVI-INT4 (4-Layer Mean: Layers 0, 10, 20, 29, `operations`, w=8, `staggered_row8k_64B`)

Even when gifting Sparse FP16 our own `staggered_row8k_64B` layout, causal Q-ingress prefetch, Bank-15 append overlap, and 616-cycle Root (with 0 cycles charged for Top-K scoring or sorting):

| Method (FP16, 341 warm in 7.5 MiB SRAM) | Order | Sharding | Avg Bursts | Avg DRAM cyc | GB/s | Row Hit | Row Conf | Avg Tail | Est. 4K Attn | vs KIVI4 (`55.75 µs`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dense KIVI-INT4 (`verified_10532`)** | sequential | contiguous | 10,532 | **43,584** | **12.37** | **98.7%** | **0.8%** | **4** | **55.75 µs** | **1.00×** |
| **Dense KIVI-INT4 (`m3_causal_res64`)** | sequential | contiguous | 11,090 | **46,048** | **12.33** | **98.7%** | **0.8%** | **4** | **58.83 µs** | **1.06×** |
| `oracle_shared_k878` (byte-matched, 0 GQA union) | sorted | contiguous | 10,536 | 43,833 | 12.31 | 96.5% | 3.0% | 20,011 | 56.06 µs | 1.01× |
| `oracle_shared_k878` (byte-matched, 0 GQA union) | **unsorted** | contiguous | 10,536 | **50,417** | **10.73** | **66.8%** | **32.6%** | 24,755 | **64.29 µs** | **1.15× slower** |
| `oracle_shared_k878` (byte-matched, 0 GQA union) | unsorted | even_odd | 10,536 | 47,276 | 11.41 | 67.2% | 32.2% | 619 | 60.37 µs | 1.08× slower |
| `oracle_shared_k939` (strict 25% cold) | sorted | contiguous | 11,268 | 46,872 | 12.31 | 96.7% | 2.9% | 20,805 | 59.86 µs | 1.07× slower |
| `oracle_shared_k939` (strict 25% cold) | **unsorted** | contiguous | 11,268 | **53,878** | **10.73** | **66.8%** | **32.6%** | 25,792 | **68.62 µs** | **1.23× slower** |
| `h2o_shared_k878` (heavy-hitter) | sorted / unsorted | contiguous | 10,536 | 43,690 / 49,312 | 12.35 / 10.95 | 96.4 / 66.9% | 3.1 / 32.6% | 13,026 / 16,360 | 55.89 / 62.91 µs | 1.00× / 1.13× |
| **`per_qhead_union_k878` (realistic 9Q GQA union)** | sorted | contiguous | **28,185** | **117,112** | 12.32 | 98.3% | 1.2% | 29,174 | **147.66 µs** | **2.65× slower** |
| `per_kvhead_union_k878` (L0, 3 KV heads) | sorted | contiguous | 19,872 | 82,643 | 12.31 | 97.8% | 1.8% | 47,268 | 104.58 µs | 1.88× slower |
| `quest_p55_880tok_nometa` (metadata ignored) | sorted / unsorted | contiguous | 10,545 | 43,932 / 44,356 | 12.29 / 12.17 | 98.1 / 96.9% | 1.5 / 2.6% | 27,067 / 27,461 | 56.19 / 56.72 µs | 1.01× / 1.02× |
| **`quest_p55_880tok_withmeta` (+2,820 meta bursts)** | sorted / unsorted | contiguous | **13,365** | **55,519 / 55,890** | 12.32 / 12.24 | 98.2 / 97.3% | 1.4 / 2.3% | 26,891 / 27,227 | **70.67 / 71.14 µs** | **1.27× / 1.28× slower** |
| `quest_p40_640tok_metabudget` (640 tok + 2,820 meta) | sorted / unsorted | contiguous | 10,485 | 43,529 / 43,991 | 12.33 / 12.20 | 98.2 / 97.3% | 1.3 / 2.2% | 24,046 / 24,493 | 55.68 / 56.26 µs | 1.00× / 1.01× |

(`inventory` 4-layer averages are nearly identical: `oracle_shared_k878` sorted = `56.05 µs`, unsorted = `64.30 µs`; `per_qhead_union_k878` = `149.71 µs` [28,581 bursts]; `quest_p55_withmeta` = `70.67 µs`.)

## 3. Layout Sensitivity on Layer 0 (`operations`, `oracle_shared_k878`, `shard0=123 / shard1=755`)

On standard KV layouts (`contiguous` and `page4k_interleaved`), real SmolLM2 recency skew (`86%` of selected tokens on Shard 1!) leaves Shard 1 streaming alone on 4 banks for 80% of the attention step, triggering `tCCD_L = 5` bank-group stalls even when sorted:

| Layout | Order | w=8 DRAM cyc (GB/s) | w=16 DRAM cyc (GB/s) | Row Hit (w=8) | Row Conf (w=8) | Shard Tail (w=8) | Est. 4K Attn (w=8) |
|---|---|---:|---:|---:|---:|---:|---:|
| `contiguous` | sorted / unsorted | 57,782 (9.34) / 59,375 (9.09) | 58,677 (9.19) / 56,108 (9.61) | 97.1% / 90.9% | 2.1% / 8.3% | 45,949 / 47,909 | 73.50 / 75.49 µs |
| `page4k_interleaved` | sorted / unsorted | 51,920 (10.39) / 56,674 (9.52) | 48,224 (11.19) / 52,677 (10.24) | 97.5% / 90.6% | 2.0% / 8.6% | 41,572 / 45,399 | 66.17 / 72.12 µs |
| `staggered_row8k_64B` | sorted / unsorted | 43,668 (12.35) / 52,709 (10.23) | 44,124 (12.23) / 52,778 (10.22) | 96.8% / 66.8% | 2.8% / 32.5% | 34,093 / 42,432 | 55.86 / 67.16 µs |

## 4. Key Architectural Takeaways

1. **Unsorted token sparsity causes a 42× DRAM row-conflict explosion**: On `staggered_row8k_64B`, score-order token reads drop row-hit rate from `98.7%` to `66.8%` (`32.6%` row conflicts vs `0.78%` for Dense KIVI-INT4), losing `1.64 GB/s` (`+15%` latency) even before counting GQA union or Top-K scoring overhead.
2. **GQA head divergence is fatal for token-level sparsity on SmolLM2 (9Q:3KV)**: Realistic per-Q-head union inflates reads by **`2.68×`** (`147.7–149.7 µs`, **2.65× slower** than Dense KIVI-INT4); even separate-KV-head storage suffers **`1.61×–1.97×`** union amplification (`104.6 µs` on L0).
3. **Quest 16-token page sparsity recovers row locality (`98.2%` hits) but pays a steep metadata tax**: Reading the `235` cold pages' FP16 min/max K metadata (`2,820` bursts; storing 30 layers in SRAM would consume `5.16 MiB` = 69% of the 7.5 MiB warm cache) pushes `p55` to **`70.67 µs` (+27% slower)**; matching KIVI-INT4's byte budget (`p40_metabudget`) forces dropping **83% of all cold tokens** (only 640 cold tokens kept).
4. **Dense KIVI-INT4 dominates on DRAM physics**: Even under strict **Codex M3** causal accounting (`11,090` bursts with 64-token FP16 residual buffer + unshared K-tile metadata = `58.83 µs`), Dense KIVI-INT4 achieves **`12.33–12.37 GB/s` (`98.7%` row hits, `4`-cycle shard tail)** with **zero GQA union inflation, zero Top-K scoring/sorting hardware, and 100% full-context retention**.

## Files & Reproduction

- `sparse_trace_lib.py`: Exact 45,060-burst FP16 physical address tables (`contiguous`, `page4k_interleaved`, `staggered_row8k_64B`), sparse trace writer, Ramulator wrapper, and 500 MHz RTL estimator.
- `run_sparse_vs_kivi4.py`: Executes all 6 Dense KIVI-INT4 references + 332 real SmolLM2 sparse Ramulator replays into `results.json`.
- `results.json`: Full machine-readable results for all 338 Ramulator runs + 4-layer aggregations.

```sh
RAMULATOR=/private/tmp/nmc-kv-bank.QpXsCp/ramulator2
BANK="/Users/Admin/Documents/学院/computer architecture/NMC_kv_bank_validation_20261207"
SRC="/Users/Admin/Documents/学院/computer architecture/NMC_autoresearch_20261209/dram_sched"
EXT="/Users/Admin/Documents/学院/computer architecture/NMC_autoresearch_20261209/external_cmp/sparse_vs_kivi4"

mkdir -p /tmp/nmc_ext_sparse_dram
clang++ -std=c++20 -O2 -I"$RAMULATOR/src" -I"$RAMULATOR/ext/fmt/include" \
  "$SRC/replay_sched.cpp" -L"$RAMULATOR" -lramulator -Wl,-rpath,"$RAMULATOR" \
  -o /tmp/nmc_ext_sparse_dram/replay_sched
python3 "$EXT/dram/run_sparse_vs_kivi4.py" \
  --indices "$EXT/accuracy/real_sparse_indices.json" \
  --replay /tmp/nmc_ext_sparse_dram/replay_sched \
  --config "$BANK/ddr4_config.json" \
  --work /tmp/nmc_ext_sparse_dram/runs \
  --out "$EXT/dram/results.json"
```
