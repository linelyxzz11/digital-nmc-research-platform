# SmolLM2-135M 近存计算（NMC）架构研发进展与阶段总结报告（v1.0）

- **报告版本**：`v1.0`（截至 `2026-12-09`）
- **目标模型**：`HuggingFaceTB/SmolLM2-135M-Instruct`（固定修订 `12fd25f77366fa6b3b4b768ec3050bf629380bac`：`30` 层、`d=576`、`9` 个 Q 头 / `3` 个 KV 头 [3:1 GQA]、`d_h=64`、`d_ff=1536`、`V=49,152`）
- **硬件包络**：`8×8` NoC Mesh、`8 MiB` 片上 SRAM（其中 `7.5 MiB` 持久 KV 缓存 + `0.5 MiB` 暂存）、`256 MiB` 逻辑 DRAM 预算、`1× DDR4-1600K x64`（理论峰值 `12.8 GB/s`，`tCK = 1.25 ns`）、`4 GB/s` 主机链路（按 `500 MHz` 假设折算 `8 B/cycle`）
- **验证基线**：Verilator `5.050`、Ramulator `2.1`（固定提交 `7bead6cb7c4b03e095c6d4769ae3181a8e0bf6da`），并经独立 Codex 审计员完成 **Round 1** 与 **Round 2** 复现审查（详见 [`frozen_conclusions.md`](frozen_conclusions.md)）

---

## 一、执行摘要（Executive Summary）

自中期阶段建立 `8×8` NoC Mesh 近存计算（NMC）原型以来，本项目围绕 **SmolLM2-135M-Instruct** 单 token 推理（Decode）的访存瓶颈，完成了从 **中期投影映射 → FFN 通信墙诊断 → 4K KV Attention RTL 闭环 → Autoresearch 跨层联合优化 → 外部稀疏注意力路线对比 → HX1P35 FPGA 交付包** 的完整技术演进：

1. **揭示核心瓶颈（中期后）**：25-band FFN 全量 RTL 实测与带宽敏感性分析表明，经由单入口 `4 GB/s` 主机链路搬运权重是最大性能墙（权重传输占 30 层 FFN 设备周期的 `83.15%`，源端供给翻倍仅缩短 `0.90%` 权重时间）。
2. **4K KV Attention RTL 实现数量级跃升（已通过 Codex Round 1 独立复现）**：在 `1× DDR4-1600K x64` 真实 Ramulator 回调驱动的 Verilator 端到端仿真中，Layer-0 4K 单步注意力周期从最初的连续布局 **`198,411` cyc** 演进至：
   - **无损 FP16 集成版**：**`117,573` cyc**（按 500 MHz 假设折算 `235.15 µs`，Root 仅 `616` cyc，`576/576` Q24 比特精确）；
   - **对称 INT8 集成版**：**`55,848` cyc**（`111.70 µs` @ 500 MHz 假设，较 FP16 基准提速 `2.27×`，较同精度 4 GB/s 集中式模型提速 `3.05×`）；
   - **KIVI-INT4 集成版**：**`27,868` cyc**（`55.74 µs` @ 500 MHz 假设，较 FP16 基准提速 `4.56×`，较 FP16 4 GB/s 集中式模型提速 `12.95×`）。
3. **全模型 30 层统一近存路线（建模分析 + Ramulator 实测）**：将线性层权重（`QKV/O + FFN`）迁入同通道 `12.3 GB/s` 近存 DDR4（消除 `4 GB/s` 链路墙），并复用 `down_proj` 激活向量（削减非权重暴露开销 **`77.6%`**，`3.514 → 0.788 ms`），结合 AWQ W4-g32 量化，30 层 Transformer Block 4K 建模延迟从 `48.26 ms`（W8/FP16 集中式）降至 **`12.86 ms`**（W8+INT8）、**`9.54 ms`**（AWQ W4-g32+INT8）与 **`7.86 ms`**（AWQ W4-g32+KIVI4）（注：该项为 30 层 Block 组合模型，不含 `lm_head` 与主机非线性算子，详见第四节边界说明）。
4. **外部路线横向对比（已通过 Codex Round 2 独立复现）**：在修复 KIVI-INT4 严格因果性（后缀替换实验最大 logit 偏差为 **`0.0`**）后，基于真实 SmolLM2 4K 稀疏索引完成 **338 组 Ramulator 重放**。结果表明，未排序稀疏访问会导致 DDR4 行命中率从 **`98.65%` 骤降至 `66.81%`**，GQA 3:1 结构引发 **`1.61×–2.68×`** 并集读放大，而页级稀疏（Quest 风格）需承担 `2,820` bursts/层元数据开销；密集因果 KIVI-INT4 在近 `1/4` 冷读预算下展现出优异的访存规律性与长上下文生成稳定性。
5. **FPGA 工程落地**：已完成 HX1P35 KV Attention 交付包并推送至 `digital-nmc-research-platform`（分支 `fpga/hx1p35-kv-attention-handoff`，提交 `a8a3f8f`），通过 `4/4` Verilator 协议与 `576/576` Q24 比特精确验证。

---

## 二、阶段演进与技术主线

```mermaid
flowchart LR
    M["中期基础<br/>8x8 NoC Mesh + Mapper<br/>k/v_proj 2,694 cyc"] --> FFN["FFN 通信墙诊断<br/>579k -> 542k -> 413k cyc<br/>暴露 4 GB/s 链路瓶颈"]
    FFN --> KV1["4K KV Attention 闭环<br/>Ramulator 12.12 GB/s<br/>198k -> 171k -> 127,011 cyc"]
    KV1 --> AUTO["Autoresearch 联合优化<br/>DRAM调度 + RTL重构 + KV量化<br/>FP16 117.6k / INT8 55.8k / KIVI4 27.9k"]
    AUTO --> FULL["全模型 30L 统一近存<br/>Bank-Side Linear + 激活复用 + AWQ<br/>48.26 ms -> 12.86 / 9.54 / 7.86 ms*"]
    AUTO --> EXT["外部稀疏路线对比<br/>338 组 Ramulator + 因果 KIVI4<br/>揭示行命中崩塌与 GQA 放大"]
    AUTO --> FPGA["HX1P35 FPGA 交付<br/>4/4 Verilator + 576/576 Q24<br/>分支 a8a3f8f"]
```

---

## 三、核心技术突破与实证数据

### 3.1 中期映射与 FFN 通信墙诊断
- **投影算子映射验证**（[`smollm2_projection/results.json`](../../smollm2_projection/results.json)）：在真实 SmolLM2 Layer-0 `k_proj`/`v_proj`（`192×576`，`4×8` 网格，`window=8`）上，`compact + tree` 归约仅需 **`2,694` cyc**（输入 `1,711` cyc），显著优于 `spread + tree`（`2,979` cyc）和 `compact + central`（`3,761` cyc），`192/192` 输出全部正确。
- **25-Band FFN RTL 与宿主链路瓶颈**（[`NMC_ffn_stream_20261207/README.md`](../../NMC_ffn_stream_20261207/README.md)、[`NMC_auto_research_20261207/communication/method.md`](../../NMC_auto_research_20261207/communication/method.md)）：
  - 在 `32` Worker（每 Worker `32 KiB` 权重 SRAM）、`4 GB/s` 共享源约束下，引入局部双入口（Local Ingress）将权重 flit-hops 从 `2,286,144` 降至 `1,404,864`（`-38.5%`），引入 Ping-Pong 权重 Bank 将单层 FFN 周期从 **`579,190` → `542,266` cyc**（后续重叠源进一步降至 `413,279` cyc）。
  - 敏感性实验证实，将数据源供给从 `8` 翻倍至 `16 B/cycle` 仅缩短 **`0.90%`** 权重时间（30 层仅省 `0.322 ms`），彻底证实瓶颈在于 `4 GB/s` 主机链路而非片上计算。这一结论直接确立了“**把冷 KV 与线性权重迁入近存 DDR4 通道**”的架构转向。

### 3.2 4K KV Attention RTL 闭环与 Phase 3 深度优化
- **第一阶段（4K 闭环基准）**：
  - [`NMC_kv_bank_validation_20261207/README.md`](../../NMC_kv_bank_validation_20261207/README.md) 确立了 `1× DDR4-1600K x64` 真实时序重放基线（4K 冷 KV = `3,755` tokens = `45,060` 笔 64B 读，2-shard `w=8` 页交错达 **`12.12 GB/s`**）。
  - [`NMC_kv_attention_rtl_20261207/reciprocal/results.json`](../../NMC_kv_attention_rtl_20261207/reciprocal/results.json) 通过页交错 + 共享倒数 Root，将单层周期从 `198,411`（连续）→ `171,138`（恢复除法）降至 **`127,011` cyc**（`254.02 µs` @ 500 MHz 假设，Root 从 `51,850` 降至 `7,723` cyc），`576/576` Q24 比特精确。
- **第二阶段（Autoresearch 三路正交协同优化）**：
  1. **DRAM 调度与 Bank-Group 交错**（[`dram_sched/README.md`](../dram_sched/README.md)）：定位了双 Shard 同相访问触发 `tCCD_L=5` 与同步跨行停顿两大根因，提出 `staggered_row8k_64B` 错位 8 KiB 行边界布局 + 共享信用池 + 因果周期-0 冷预取/Bank-15 追加重叠，将 FP16 通道带宽推至 **`12.332 GB/s`（理论数据+刷新上限的 `99.68%`）**。
  2. **Attention Root 与 Shard 微架构重构**（[`rtl_opt/results.json`](../rtl_opt/results.json)）：
     - **616-Cycle Radix-4 流水 Root**：跳过前 24 个必然为 0 的商位，2-bit/cyc 后台求倒数 + 6 级 `II=1` 乘校流水线，将 Root+输出从 `7,723` 压缩至 **`616` cyc（`12.54×` 加速）**，逼近 576 拍输出下限。
     - **Ping-Pong + `DOT || UPDATE` 重叠 Shard**：将单 token 计算周期从 `30` 压缩至 `12`（FP16）和 `9`（INT8/INT4），FP16 峰值暂存 SRAM 降 **`2.36×`**（`106,368 → 45,120 B`），并直接打破 2-Shard 下的 INT4 计算墙（无需扩容至 4 Shards）。
  3. **片内近存 KV 量化**（[`kv_quant/README.md`](../kv_quant/README.md)、[`kv_quant/int4_rtl/results.json`](../kv_quant/int4_rtl/results.json)）：将冷 KV 体积压缩 `2.12×`（INT8，`396 B/tok`）至 `4.28×`（KIVI-INT4，`228 B/tok`），同步放大 `7.5 MiB` 温 SRAM 容量（`341 → 661 / 1,140` tokens）。

**表 1：Phase 3 端到端 4K Layer-0 Attention RTL 集成结果（全部经 Codex Round 1 独立重建复现）**

| 配置方案（2 Shards，因果重叠） | 冷读 64B 次数 | DRAM 周期 (`1.25 ns`) | 有效带宽 | Verilator 周期 | Root+输出 | 反压压力测试周期 | 500 MHz 建模时间* | 较 FP16 NMC | 较同精度 4 GB/s 集中式 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 基准：Shared-Reciprocal FP16 | `45,060` | `190,167` | `12.13 GB/s` | `127,011` | `7,723` | `127,587` | `254.02 µs` | `1.00×` | `2.84×` |
| **Stacked Lossless FP16** (`64B w8`) | `45,060` | `187,096` | `12.33 GB/s` | **`117,573`** | **`616`** | `117,829` | `235.15 µs` | `1.08×` | `3.07×` |
| **Stacked INT8** (`256B w16`) | `21,255` | `88,343` | `12.32 GB/s` | **`55,848`** | **`616`** | `56,104` | `111.70 µs` | **`2.27×`** | **`3.05×`** |
| **Stacked KIVI-INT4** (`256B w16`) | `10,532` | `43,580` | `12.37 GB/s` | **`27,868`** | **`616`** | `28,124` | `55.74 µs` | **`4.56×`** | **`3.04×`** |

*\*注：`500 MHz` 为时钟假设，尚待目标工艺/FPGA 综合与 STA 时序签核（见第四节 B1）；INT8 与 KIVI4 的 `64B w8` 变体分别仅多 2 个周期（`55,850` / `27,870` cyc）。*

### 3.3 全模型 30 层架构演进（统一近存线性层 + 激活复用 + AWQ W4）
- **统一近存线性权重**（[`full_model/bank_side_linear/README.md`](../full_model/bank_side_linear/README.md)）：将 30 层 W8 线性权重（`101.25 MiB`）与 4K FP16 KV（`90 MiB`）共置于 `256 MiB` 近存 DDR4（总计 `191.25 MiB`）。独立 Ramulator 重放（2-shard `w=32`）实测 W8 仅需 **`8.636 ms/30L`**（含行尺度敏感性 `8.658 ms`），W4 asym-g64 仅需 **`4.866 ms/30L`**，W4 asym-g32 仅需 **`5.402 ms/30L`**，行命中率稳定在 **`98.9%`**。
- **`down_proj` 激活向量复用**（[`full_model/joint_eval/README.md`](../full_model/joint_eval/README.md)）：审计发现 `down_proj` 在 9 个 band 上重复加载同一份 `1,536 B` SwiGLU 激活（`4,531 cyc × 9`），消除 8 次冗余加载可节省 **`36,248 cyc/层`（`2.175 ms/30L`）**，将非权重暴露开销从 `3.514 ms` 建模压降至 **`0.788 ms`（`-77.6%`）**。
- **30 层 Block 建模帕累托前沿**（[`full_model/awq_w4/README.md`](../full_model/awq_w4/README.md)）：

| 30 层配置（权重 + KV） | 4K 30L Block 建模延迟* | vs W8/FP16 集中式 (`48.26 ms`) | vs 同精度 4 GB/s 集中式 | 5-Prompt PPL（参考 `2.8984`） | 16-Tok 贪婪一致 (`ops`/`inv`) | 8K DRAM 占用 (`≤256 MiB`) |
|---|---:|---:|---:|---:|---:|---:|
| **`W8 + INT8 KV`**（生产稳健点） | **`12.86 ms`** *(集成态 `12.77 ms`)* | `3.75×` *(3.78×)* | `2.86×` *(2.88×)* | `2.8997` (`+0.04%`) | `16/16` / `16/16` | `194.06 MiB` (PASS) |
| **`AWQ W4-g32 + INT8 KV`** | **`9.54 ms`** (`6.19 + 3.35`) | `5.06×` | `2.81×` *(未舍入 `2.82×`)* | `2.9129` (`+0.50%`) | `16/16` / `16/16` | `156.09 MiB` (PASS) |
| **`AWQ W4-g32 + KIVI4 KV`** | **`7.86 ms`** (`6.19 + 1.67`) | `6.14×` | `2.76×` | `2.9307` (`+1.11%`)† | `16/16` / `16/16` | `116.72 MiB` (PASS) |

*\*注：以上为 30 层 Transformer Block 组合模型，不含 `lm_head`（W8 约 `28.31 MB`，`4 GB/s` 下限 `7.08 ms` / `12.12 GB/s` 下限 `2.34 ms`）与主机非线性算子（建模 `~0.50 ms`）。†该行 PPL 测于 Round 2 因果 KIVI4 修复前，且 AWQ 尺度折叠与打包线性通路尚未硬件化（见第四节 B3）。*

### 3.4 外部稀疏注意力路线对比（同近 1/4 冷读预算）
针对“为何选择密集量化 KIVI-INT4 而非 FP16 稀疏 Top-K”的核心架构选型问题，我们在 [`external_cmp/sparse_vs_kivi4/`](../external_cmp/sparse_vs_kivi4/) 完成了全量对照实验，并经 Codex Round 2 独立复现：

1. **因果 KIVI-INT4 软件修复通过验证（Round 1 B2 软件侧关闭）**：保留 4 个 FP16 Sink + 仅对已闭合的 64-token tile 量化 + 尾部不足 64 token 保留 FP16 残差缓冲。Codex 独立执行同长度后缀替换检验（位置 `37`、`66–68`、`70`、`130–132`），所有未改前缀的最大 logit 偏差严格为 **`0.0`**；5-prompt PPL 为 **`2.89851` vs FP16 `2.89844`（`+0.002%`）**，4K `operations`/`inventory` 贪婪生成均达 **`16/16`**。
2. **338 组真实 SmolLM2 4K 稀疏索引 Ramulator 重放（字节级复现）**：
   - **行命中率崩塌**：在 `staggered_row8k_64B` 上，按注意力分数顺序读取（`K=878`，`10,536` bursts）使 DDR4 行命中率从 **`98.65%` 暴跌至 `66.81%`**（行冲突 `0.78% → 32.59%`，`64.29 µs` vs 排序后 `56.07 µs`）。
   - **GQA 并集读放大**：SmolLM2 的 `9Q:3KV` 结构下，30 层平均每 KV 头并集放大 **`1.607×–1.626×`**，全 9Q 头并集放大 **`2.540×–2.584×`**（4 层整 token 重放均值为 `28,185` bursts = `2.675×`，`147.66 µs`；即便 Codex 构造按头选择性读取反事实测试，仍需 `17,795–18,011` bursts / `92.38–93.67 µs` DRAM 排空，高于密集 KIVI-INT4）。
   - **页级稀疏元数据税与等预算权衡**：Quest 风格 16-token 页元数据需 `180,480 B` = **`2,820` bursts/层**（30 层共 `5.164 MiB`）。在 Codex 等预算敏感性测试（`~11,090` bursts，估测延迟均在 `~58.8 µs`）中，密集因果 KIVI-INT4 在 `inventory` 4K 长上下文上显著更稳健（ΔPPL64 `+0.92%`、`16/16` 贪婪一致 vs Quest `P43` ΔPPL64 `+5.20%`、`14/16`；静态 H2O 代理退化至 `1/16`）。
   - **严谨结论边界（按 Codex Round 2 要求）**：在所测 SmolLM2-135M 检查点、4K 提示词与稀疏代理下，密集因果 KIVI-INT4 规避了未排序行冲突与 GQA 并集读放大，在近 1/4 冷读预算下提供了更优的质量—延迟工作点（不将其泛化为“在所有轴上严格支配一切可部署稀疏算法”）。

### 3.5 HX1P35 FPGA 交付包进展
- 已完成独立可移植 RTL 交付目录 `src/fpga/kv_attention_hx1p35/`，并推送至 `github.com/linelyxzz11/digital-nmc-research-platform`（分支 `fpga/hx1p35-kv-attention-handoff`，提交 `a8a3f8f`）。
- 已通过 **`4/4` Verilator 功能/流协议测试** 与 **`576/576` Q24 比特精确校验**；下一步将在 HX1P35 目标板上完成综合、布局布线（P&R）、资源统计与实际 `f_max` 时序签核。

---

## 四、独立审计门禁（Codex Round 1 & Round 2）与发表前收口项

两轮独立审计确认了所有已发布的 **RTL 周期数、Ramulator DRAM 轨迹、338 组稀疏重放及软件因果修复** 的可复现性，同时明确了最终论文发表与流片/上板签核前必须闭环的 **三项关键门禁（Tier C）**：

| 编号 | 级别 | 核心缺口 | 收口动作 |
|---|---|---|---|
| **B1** | **Blocker** | **500 MHz 时序签核缺失**：三类 Shard 的单周期 `UPDATE` 含 `max/sub → exp_neg（两级串行乘）→ P×V → acc`，Root 含 65/128-bit 宽路径，Verilator 无法证明 2 ns 时序收敛。 | 在 HX1P35 FPGA 或目标 ASIC 工艺库上执行综合 + P&R + STA，报告真实 `f_max`、最差裕量、面积与功耗；必要时切分 `exp→PV` 与宽加法树流水级。 |
| **B3** | **Blocker** | **打包线性通路、共享 AWQ 折叠与全 Token TPOT**：线性重放目前为纯权重顺序流；AWQ 逐投影独立寻优未强制 RMSNorm/GQA 共享尺度约束；30L Block 和未计入 `lm_head` 与主机算子。 | 实现共享尺度 AWQ 校准与打包 W4/W8 GEMV（含非对称零点修正），在单一依赖精确时间线上联合仿真 `QKV→RoPE/KV→Attn→O→FFN→lm_head`，报告完整 TPOT。 |
| **M3** | **Major** | **KIVI-INT4 物理缓存状态机精确记账**：`11,090`-burst 轨迹将 4 个空残差槽计为活跃 token，且按摊销 `228 B/tok` 算得 `920` 温容量（按完整 `768 B` K-tile 元数据记账会超支 `320 B`，实际最多 `918` 温 token、对应 `11,123` 冷读 = `57.775 µs`），且尚未计入闭合 tile 刷写（`14,592 B/层`）。 | 构建单一因果、按 token 寻址的物理缓存状态机，统一导出活跃 SRAM 占用、FP16 残差写入与跨 tile 闭合刷写（`p50/p95/p99`），并在 RTL 验证混合 FP16-残差/INT4-冷读模式。 |

*(其余次级改进项——含拓扑公平带宽扫描 M2、更大规模留出评测集 M4 及稀疏元数据屏障硬化 R2——已完整登记于 [`frozen_conclusions.md`](frozen_conclusions.md) Tier C。)*

---

## 五、下阶段优先级建议

1. **P0（硬件闭环）**：在 HX1P35 工程上跑通综合/P&R/STA，拿到首个实测资源与 `f_max` 锚点（关闭 B1）。
2. **P0（KIVI-INT4 物理记账）**：落地统一因果缓存状态机（`918` 温 / `11,123` 冷读 + FP16 残差写入 + tile 闭合刷写），彻底关闭 M3。
3. **P1（全模型端到端 TPOT）**：实现共享尺度 AWQ 校准与打包 W4/W8 线性调度，并把 `lm_head` 与主机算子纳入统一 30 层时间线（关闭 B3）。
4. **P2（论文评测加固）**：扩展长上下文留出集与同组粒度 RTN vs AWQ 消融（M4），补齐带宽匹配基线扫描（M2）。
