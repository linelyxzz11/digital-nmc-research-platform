# SmolLM2-135M Near-Memory Computing (NMC) — Frozen Conclusions Ledger (v1.0)

- **Version**: `v1.0`
- **Last Synced**: `2026-12-09`
- **Model Anchor**: `HuggingFaceTB/SmolLM2-135M-Instruct` (pinned revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`, `L=30`, `d=576`, `H_q=9`, `H_kv=3` [GQA 3:1], `d_h=64`, `d_ff=1536`, `V=49,152`)
- **Simulator Anchors**: Verilator `5.050`, Ramulator `2.1` (pinned commit `7bead6cb7c4b03e095c6d4769ae3181a8e0bf629380bac`, `1× DDR4-1600K x64`, `tCK = 1.25 ns`, `12.8 GB/s` peak, `4` bank groups × `4` banks preset with `8` physical banks selected for reads)
- **Audit Gate Authorities**: Independent Codex Auditor [`review_round1.md`](../codex_review/review_round1.md) (`NEEDS FIX`) & [`review_round2.md`](../codex_review/review_round2.md) (`NEEDS FIX`)

> **Governance Rule**: Only items in **Tier A** may be stated as unconditional facts. Items in **Tier B** MUST carry their exact scope qualifiers. Items in **Tier C** are open blockers/major items that MUST NOT be claimed as closed until independently verified.

---

## Tier A — Frozen & Codex-Reproduced Facts

These measurements have been verified from primary workspace artifacts and independently reproduced (byte-for-byte or exact cycle/value match) by the Codex Auditor in Round 1 or Round 2.

### A1. Midterm → Post-Midterm & 4K FP16 KV Attention Baseline
1. **SmolLM2 Projection Mapping (`smollm2_projection/results.json`)**:
   - Layer-0 `k_proj` and `v_proj` (`192×576`, `4×8` grid, window `8`, `192/192` correct outputs): `compact + tree` completes in **`2,694` cycles** (`1,711` input cycles) vs `spread + tree` **`2,979` cycles** (`2,003` input) vs `compact + central` **`3,761` cycles** (`1,711` input). Relative L2 error: `0.01901` (`k_proj`), `0.06198` (`v_proj`).
2. **25-Band FFN RTL & Host-Link Wall (`NMC_ffn_stream_20261207/README.md`, `NMC_auto_research_20261207/communication/method.md`)**:
   - Layer-0 25-band W8A8 FFN RTL (`32` Workers, `32 KiB` weight SRAM/Worker, `8 B/cycle` = `4 GB/s` @ assumed 500 MHz, `2,654,208` weight bytes, `3,648` INT32 outputs): Baseline **`579,190` cycles** (`498,239` exposed weight wait, `2,286,144` weight flit-hops) → Local ingress **`579,090` cycles** (`1,404,864` flit-hops) → Ping-pong Banks **`542,350` cycles** (`461,367` exposed wait) → Combined **`542,266` cycles** (`461,307` exposed wait, `1,404,864` flit-hops).
   - Weight transfer sensitivity (`method.md`): Doubling source supply from `8` to `16 B/cycle` reduces weight time by only **`0.90%`** (`0.322 ms`/token extrapolated across 30L), proving the single-ingress 4 GB/s link / 8-in-flight path is structurally saturated (`83.15%` of 30L FFN device cycles in reload baseline).
3. **4K FP16 KV Attention RTL Baseline Closure (`NMC_kv_bank_validation_20261207/README.md`, `NMC_kv_attention_rtl_20261207/reciprocal/results.json`)**:
   - Ramulator 2.1 DDR4-1600K x64 4K cold KV replay (`3,755` cold tokens × `768 B` = `2,883,840 B` = `45,060` 64B reads; `7.5 MiB` warm SRAM = `341` FP16 tok/layer): 2-shard, `w=8`, 4 KiB page-interleaved achieves **`12.12 GB/s`** (row conflicts `346 → 256`, `~238.0 µs` drain).
   - Verilator Layer-0 4K attention progression (`operations` case, `576/576` Q24 bit-exact): Contiguous **`198,411` cycles** → Page-interleaved restoring divider **`171,138` cycles** (`51,850` Root+delivery) → Shared-reciprocal **`127,011` cycles** (`7,723` Root+delivery, `-25.78%` vs divider, `-35.99%` cumulative vs contiguous; stress cases `127,587` cycles).

### A2. Phase 3 Integrated 4K Attention RTL & DRAM Scheduling (Codex Round 1 Reproduced)
All cycle counts below were rebuilt from source in Verilator `5.050` and Ramulator `2.1` by Codex Round 1 (`review_round1.md` §2) and matched byte-for-byte on the integrated JSON and headline FP16/KIVI4 callback traces:

| Layer-0 4K Operations Replay (2 Shards, Causal Overlap) | Cold 64B Reads | DRAM Cycles (`1.25 ns`) | Effective DRAM BW | Fresh Verilator Cycles | Shard Done (`0` / `1`) | Root + Delivery | Stress (`+STRESS`) Cycles | Peak Staged SRAM | Modeled Time @ 500 MHz* |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **Stacked Lossless FP16** (`opt5_prefetch_overlap_w8`, 64B w8) | `45,060` | `187,096` | `12.331 GB/s` | **`117,573`** | `116,898 / 116,957` | **`616`** | `117,829` | `64,704 B` | `235.146 µs` |
| **Stacked INT8** (`int8_sym_tok_w8_staggered64B_overlap`, 64B w8) | `21,255` | `88,347` | `12.318 GB/s` | **`55,850`** | `55,197 / 55,234` | **`616`** | `56,106` | `86,320 B` | `111.700 µs` |
| **Stacked INT8** (`int8_sym_tok_w16_staggered256B_overlap`, 256B w16) | `21,255` | `88,343` | `12.319 GB/s` | **`55,848`** | `55,197 / 55,232` | **`616`** | `56,104` | `86,320 B` | `111.696 µs` |
| **Stacked KIVI-INT4** (`staggered256B_overlap_w16`, 256B w16) | `10,532` | `43,580` | `12.374 GB/s` | **`27,868`** | `27,224 / 27,252` | **`616`** | `28,124` | `137,632 B` | `55.736 µs` |

*\*500 MHz is a clock assumption; see Tier B1 and Tier C1 (Codex B1).*

- **RTL Microarchitecture Verified (`rtl_opt/results.json`)**:
  - Pipelined radix-4 shared-reciprocal Root (`rtl_opt/kv_root.sv`): **`7,723 → 616` cycles** (**`12.54×`** speedup, `871` cycles under backpressure = `9.53×`), `576/576` bit-exact Q24 words.
  - Ping-pong + overlapped `DOT || UPDATE` Shard (`rtl_opt/kv_shard.sv`): cuts shard throughput floor from `30 → 12 cyc/tok` (FP16) and `9 cyc/tok` (INT8/INT4), reducing FP16 peak staged SRAM `106,368 → 45,120 B` (`2.36×`) and removing the 2-shard compute wall for INT4 without requiring 4 shards.
  - DRAM Scheduling (`dram_sched/README.md`): `staggered_row8k_64B` + shared 8-credit pool reaches **`187,083` DRAM cycles (`12.332 GB/s`, `99.68%`** of the `186,480`-cycle DDR4-1600K data+refresh ceiling).
- **Numerical Equivalence Verified (Codex Round 1)**:
  - FP16 integrated RTL: **`576/576`** Q24 words bit-exact against prior fixed-point RTL (`reciprocal/`).
  - INT8 integrated RTL: **`576/576`** Q24 words bit-exact against prior INT8 RTL (`kv_quant/kv_shard_int8.sv`).
  - KIVI-INT4 RTL: **`576/576`** Q24 words bit-exact across stress/schedule variants; max-abs error **`6.626e-6`** vs dense KIVI4 software oracle and **`0.01534`** (`6.243%` rel-L2) vs unquantized FP16-storage oracle.

### A3. Bank-Side Linear DRAM Replay & `down_proj` Input Reuse Arithmetic (Codex Round 1 Reproduced)
- **Isolated Bank-Side DDR4-1600K Linear Weight Drain (`2` shards, `w=32`, address-only Ramulator replay)**:
  - W8 payloads: **`8.636 ms / 30L`** (`12.26–12.31 GB/s`, `98.9%` row-hit rate); Codex sensitivity with W8 FP16 row scales (`10,368 B/layer`): **`8.658 ms / 30L`**.
  - W4 asym-g64 payloads: **`4.866 ms / 30L`** (`12.21–12.30 GB/s`, `98.9%` row-hit rate).
  - W4 asym-g32 payloads (Codex sensitivity): **`5.402 ms / 30L`** (matching the `5.400 ms` modeled value).
- **`down_proj` Input-Reuse Arithmetic (`full_model/joint_eval/README.md`, Codex Round 1 verified)**:
  - In `NMC_ffn_stream_20261207/results/combined_timing.csv`, `down_proj` reloads the same `1,536 B` SwiGLU activation vector `9` times (`4,531` cycles each). Eliminating `8` redundant reloads saves **`36,248` cycles/layer (`2.175 ms / 30L`)** (`82.5%` of FFN's `43,927` exposed non-weight cycles).

### A4. Strictly Causal KIVI-INT4 Software Fix (Codex Round 2 Confirmed: B2 FIXED in Software)
Verified independently by Codex Round 2 (`review_round2.md` §2–§3) on the pinned SmolLM2-135M checkpoint:
- **Zero Future-Token Leakage**: Same-length suffix substitution at positions `37`, `66–68`, `70`, and `130–132` yields **`0.0` max absolute logit delta** across every unchanged prefix (including both closed-tile boundary transitions). Prefix-vs-128-token forward deltas are `2.141e-3` (pos `37`) and `6.433e-3` (pos `70`) (pure floating-point non-associativity).
- **Reproduced Causal KIVI-INT4 Quality (All 30 Layers)**:
  - 5-prompt PPL (`1,139` scored tokens): FP16 **`2.89844`** vs Causal KIVI-INT4 **`2.89851`** (**`+0.002%`**).
  - 4K Layer-0 rel-L2 / 30L next-token KL: `0.04964` / `0.003793` (`operations`), `0.05353` / `0.007234` (`inventory`).
  - 4K held-out last-64-token ΔPPL64: **`-0.864%`** (`4.19479 → 4.15853`, `operations`) and **`+0.915%`** (`3.99813 → 4.03472`, `inventory`).
  - 4K 16-step greedy decode match: **`16/16`** (`operations`) and **`16/16`** (`inventory`).

### A5. External Sparse FP16 vs Dense KIVI-INT4 DRAM & GQA Measurements (Codex Round 2 Reproduced)
All `338` Ramulator 2.1 replays (`6` dense + `332` sparse across layers `0, 10, 20, 29`) and `30`-layer GQA union statistics reproduced **byte-for-byte** by Codex Round 2 (`review_round2.md` §2 & §5):
- **Unsorted Score-Order Row-Hit Collapse**: On `staggered_row8k_64B` (`K=878`, `10,536` bursts), reading tokens in score order drops DDR4 row-hit rate from **`98.65% → 66.81%`** and spikes row conflicts **`0.78% → 32.59%`** (`63.021 µs` DRAM drain / `64.294 µs` est. attn vs sorted `54.792 µs` / `56.065 µs`).
- **30-Layer GQA Union Read Amplification (`K=878`)**:
  - Per-KV-head union (`3` Q heads sharing `1` KV head): **`1.607×`** (`operations`) / **`1.626×`** (`inventory`).
  - Across all `9` Q heads: **`2.540×`** (`operations`) / **`2.584×`** (`inventory`); 4-layer whole-token replay averages `28,185` bursts (**`2.675×`** vs `10,536`, `146.389 µs` DRAM drain / `147.662 µs` est. attn).
  - Codex selective-head counterfactual (`2` K + `2` V lines per selected KV head): still requires **`17,795` / `18,011`** mean bursts (`92.379` / `93.666 µs` DRAM drain), exceeding dense KIVI-INT4.
- **Quest-Style 16-Token Page Metadata Arithmetic**: Full cold sweep (`235` pages, `3` KV heads, `64` dims, FP16 min+max) = **`180,480 B` = `2,820` bursts/layer** (`5.164 MiB` across 30L). Replayed averages: `P55` + meta = `13,365` bursts (`69.399 µs` DRAM / `70.672 µs` est. attn); `P40` + meta = `10,485` bursts (`54.411 µs` / `55.684 µs`).
- **Codex Equal-Budget Sensitivity (`~11,090` bursts)**:
  - Dense KIVI4 (`11,090` bursts): `58.832 µs` est., ΔPPL64 `-0.864% / +0.915%`, greedy `16/16 / 16/16`.
  - Shared Oracle `K=924` sorted (`11,088` bursts): `58.941 / 58.926 µs` est., ΔPPL64 `-0.078% / +1.611%`, greedy `16/16 / 16/16` (lower 1-step KL: `0.001018 / 0.000895`).
  - Quest-style `P43` sorted + meta (`11,061` bursts): `58.840 / 58.853 µs` est., ΔPPL64 `-1.351% / +5.202%`, greedy `15/16 / 14/16`.

### A6. HX1P35 FPGA Handoff Package
- Committed and pushed to `github.com/linelyxzz11/digital-nmc-research-platform`, branch `fpga/hx1p35-kv-attention-handoff`, commit `a8a3f8f`, path `src/fpga/kv_attention_hx1p35/`.
- Passed `4/4` Verilator functional/protocol checks and **`576/576`** Q24 bit-exact verification.

---

## Tier B — Scoped / Caveated Results (Mandatory Wording Boundaries)

These numbers are valid and reproducible **only** under their explicit modeling/evaluation boundaries as audited by Codex Round 1 & Round 2:

1. **All Microsecond (`µs`) and Millisecond (`ms`) RTL Conversions Assume `500 MHz` (`2 ns`)**:
   - Verilator verifies cycle-accurate functional registers and handshakes only; it does **not** prove 500 MHz timing closure. Always report **cycle counts** alongside `modeled µs @ 500 MHz (assumed)` until STA sign-off (Tier C1).
2. **30-Layer Transformer Block Latency Sums Are Analytical Composition Models, Not Full-Token TPOT**:
   - Modeled 4K 30L Transformer block totals (`W8+INT8 = 12.86 ms` [or `12.77 ms` with integrated `55,848`-cyc attn], `AWQ W4-g32+INT8 = 9.54 ms`, `AWQ W4-g32+KIVI4 = 7.86 ms`, vs `48.26 ms` W8/FP16 4 GB/s centralized) compose isolated Ramulator linear weight drains, projected `0.788 ms` input-reuse non-weight overhead, and `30×` Layer-0 attention RTL.
   - They **exclude** `lm_head` (`49,152 × 576 = 28.31 MB` W8 → `7.08 ms` floor @ 4 GB/s or `2.34 ms` floor @ 12.12 GB/s), host non-linear ops (`RMSNorm`, `RoPE`, `SwiGLU`, residuals, modeled at `~0.50 ms`), and online KV quantization/packing.
3. **"Same-Precision Speedup" (`~2.76×–3.05×`) Is Topology-Specific**:
   - Reflects offloading a `4 GB/s` host-facing link bottleneck to a `~12.3 GB/s` bank-side DDR4-1600K channel under the project's warm-SRAM and transfer assumptions. Larger headlines (`3.75×–6.14×` block, `12.95×` attention) combine NMC topology gain with precision reduction.
4. **Software Quantization Accuracy Benchmarks Are Scoped Smoke/Diagnostic Probes**:
   - The 5-prompt PPL set (`1,139` scored tokens) is dominated by two templated logs (`1,022 / 1,139` ≈ `90%`).
   - All software accuracy runs retain floating-point activations, linear arithmetic, and `lm_head`.
   - The Round 1 `AWQ W4-g32 + KIVI4` PPL (`2.9307`) was measured before the Round 2 causal KIVI4 fix and used independent per-projection AWQ scales (`Q(W*s)/s` in dense FP32, not packed weights).
5. **External Sparse Comparison Wording Boundary (Codex Round 2 §5–§6)**:
   - **Do NOT claim** "Dense KIVI-INT4 strictly dominates all deployable sparse attention on both axes."
   - **DO state**: On the pinned SmolLM2-135M checkpoint, tested 4K prompts, `staggered_row8k_64B` layout, and evaluated sparse proxies (shared oracle, per-head GQA union, Quest-style 16-token page selector, static prefill heavy-hitter proxy), Dense Causal KIVI-INT4 achieves a strong quality–latency operating point at a near-quarter cold-read budget—avoiding unsorted row-hit collapse (`98.7% → 66.8%`) and GQA union amplification (`1.61×–2.68×`), and outperforming the tested Quest-style (`P40`/`P43`/`P55`) and static heavy-hitter proxies on `inventory` greedy/PPL stability at matched or lower DDR4 traffic.
   - Note that the Quest-style trace did not enforce a global metadata-to-payload scoring barrier (`7` payload requests issued before final metadata callback in L0 `P40`), and the H2O proxy is a static prefill heuristic rather than dynamic bounded-cache eviction.
6. **Cycle-0 Cold Prefetch & Bank-15 Append Scope (Codex M1)**:
   - Causal within an isolated single-step replay (cold addresses known at cycle 0; append writes trigger after modeled ingress). Durable multi-token allocation into the striped layout and Bank-15 vs Bank-13 write-tail delta (`187,096` vs `187,107` DRAM cycles under overlap) are single-step measurements.
7. **HX1P35 FPGA Handoff Status**:
   - Functional RTL simulation and bit-exactness are verified; on-board synthesis, place-and-route, resource utilization, and timing closure on HX1P35 are not yet measured.

---

## Tier C — Open Items Before Publication / Final Sign-Off

These items remain open per Codex Round 1 (`review_round1.md`) and Round 2 (`review_round2.md`) and gate final paper/tapeout sign-off:

| ID | Severity | Source | Summary of Gap | Required Closure Action |
|---|---|---|---|---|
| **C1 (B1)** | **Blocker** | Round 1 | **500 MHz Timing Closure (STA)**: All 3 shards pack `max/sub → exp_neg (2 serial muls) → P×V → acc` in one `UPDATE` cycle and `DOT` has 6-level 90-bit trees; Root has wide 65-bit/128-bit single-cycle stages. | Synthesize + P&R + STA on target FPGA (e.g., HX1P35) or ASIC cell library with `2 ns` constraint (or report actual achievable `f_max`, worst slack, area, power); pipeline `exp→PV` and wide reductions as needed. |
| **C2 (B3)** | **Blocker** | Round 1 | **Realizable Packed Linear + Shared AWQ Folding + Full-Token TPOT**: Linear replay is weight-only sequential DRAM drain; AWQ searches per-projection scales without enforcing shared RMSNorm/GQA folding or packed W4 zero-offset (`s_g·Σx_iq_i + z_g·Σx_i`); `lm_head` and host ops are excluded from block sums. | Implement shared-scale AWQ calibration + packed W4/W8 GEMV datapath; run a single dependency-accurate 30L timeline (`QKV → RoPE/KV → Attn → O → gate/up → SwiGLU → down → lm_head`) with coupled credits and report full-token TPOT. |
| **C3 (M3)** | **Major** | Round 1 & 2 | **Exact KIVI-INT4 Physical Cache State Machine**: `11,090`-burst trace counts 4 empty residual slots as live tokens and uses amortized `228 B/tok` for warm capacity (`920` warm overflows `209,920 B` by `320 B` under whole `768 B` K-tile records → max `918` warm, `11,123` cold reads = `46,220` DRAM cyc / `57.775 µs`); append still uses 4-burst packed INT4 rather than FP16 residual write + `14,592 B/layer` tile-close flush. | Build one causal token-addressed cache state machine deriving live SRAM occupancy, K-tile metadata residency, FP16 residual appends, and multi-token tile-close flushes (`p50`/`p95`/`p99`), and verify mixed FP16-residual + INT4-cold RTL. |
| **C4 (M2)** | **Major** | Round 1 | **Topology-Fair Baseline Sweep**: Same-precision comparison currently compares `12.3 GB/s` bank-side NMC against a `4 GB/s` link-limited centralized model without a direct-DRAM-bandwidth or area/power-matched accelerator baseline. | Add a matched-DRAM-bandwidth / link-bandwidth sweep and area/power-normalized comparison arm. |
| **C5 (M4)** | **Major** | Round 1 & 2 | **Held-Out Generalization & Task Evaluation**: Current accuracy relies heavily on 2 templated logs (`90%` of 5-prompt tokens) and native-prefill greedy agreement; RTN vs AWQ was compared across mismatched group sizes (`g64` vs `g32`). | Evaluate on frozen held-out diverse long-context corpora (`4K`/`8K`), compare RTN vs AWQ at matched group size (`g32` & `g64`), and report downstream task accuracy / uncertainty intervals. |
| **C6 (R2)** | **Major** | Round 2 | **External Sparse Protocol Hardening**: Quest trace lacked a global metadata-to-payload barrier; H2O was a static prefill proxy; 5-prompt sparse policy differed from 4K policy. | Enforce metadata→selection→payload barrier for Quest, add stateful eviction (or explicitly label static prefill heuristic), and evaluate matched byte–quality–latency curves at the corrected M3 dense budget. |
