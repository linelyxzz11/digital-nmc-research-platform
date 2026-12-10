# SmolLM2-135M Near-Memory Computing (NMC) Research Repository

本仓库整理自 `computer architecture` 目录下的多阶段实验与历史 PR，采用**主线 + 分支归档（Branch-Archive）**的标准 Git 架构：

- **`main` 分支（当前默认，`v1.0-autoresearch`）**：仅保留最新 v2 跨层联合优化主线、完整报告/审计记录，以及主线脚本直接依赖的共享基线（`baselines/`）。所有 Python 脚本已改为仓库相对路径，不再依赖本机绝对路径或带日期的平铺目录。
- **`archive/*` 分支 + 对应 Tag**：完整保留早期各阶段 PR 与旧版本快照，按需随时 `git checkout` 查看或复现。

---

## Git 分支与版本映射

| 分支 | Tag | 对应阶段 / 原目录 | 说明 |
|---|---|---|---|
| `main` | `v1.0-autoresearch` | Phase 3（原 `NMC_autoresearch_20261209` + 共享基线 + 架构图） | 当前研发主线（DRAM 调度、RTL 重构、KV 量化、全模型 30L、外部稀疏对比、B1/B3/M3 收口） |
| `archive/phase2-kv-v1` | `v0.3-kv-v1` | Phase 2（原 `NMC_kv_attention_20261207`、`NMC_kv_bank_validation_20261207`、`NMC_kv_attention_rtl_20261207`） | 4K KV Attention v1 软件/Ramulator/RTL 闭环 |
| `archive/phase1-ffn` | `v0.2-ffn` | Phase 1（原 `NMC_strong_baseline_20261207`、`NMC_auto_research_20261207`、`NMC_ffn_rtl_20261207`、`NMC_ffn_stream_20261207`、`NMC_ffn_feeder_20261207`） | FFN 通信墙诊断、RTL 延迟消融、局部双入口与 Ping-Pong 权重流 |
| `archive/phase0-projection` | `v0.1-projection` | Phase 0（原 `smollm2_projection`） | 中期 8×8 NoC Mesh `k_proj`/`v_proj` 投影映射原型 |

> 切换查看历史版本示例：
> ```bash
> git checkout archive/phase1-ffn   # 查看 Phase 1 FFN 全部实验
> git checkout main                 # 切回最新主线
> ```

---

## `main` 分支目录结构

```text
nmc-smollm2/
├── docs/
│   ├── reports/          # 阶段总结报告 (project_progress_report.md, frozen_conclusions.md, placement_ablation.*)
│   ├── reviews/          # 独立审计记录 (Codex Round 1 & Round 2)
│   └── figures/          # 架构与进展图 (NMC_Architecture_Progress.svg/.png)
├── baselines/            # main 主线脚本直接依赖的共享基线
│   ├── ddr4_config.json
│   ├── kv_attention_sw/
│   ├── kv_attention_rtl/
│   └── ffn_stream_results/
├── dram_sched/           # DRAM Bank-Group 错位调度与量化轨迹
├── rtl_opt/              # 616-cycle Radix-4 Root 与 Ping-Pong Shard 微架构
├── kv_quant/             # INT8 / KIVI-INT4 片内近存 KV 量化与 RTL
├── integrated_rtl/       # 端到端集成 Verilator + Ramulator 验证
├── full_model/           # 全模型 30 层统一近存线性层、激活复用与 AWQ W4
├── external_cmp/         # 外部稀疏注意力路线对比 (338 组 Ramulator 重放)
├── b1_sta/               # B1 门禁：综合与 500 MHz STA 流水线收敛
├── b3_packed_tpot/       # B3 门禁：共享尺度 AWQ 打包 GEMV 与全 Token TPOT
├── m3_causal_cache/      # M3 门禁：严格因果 KIVI-INT4 物理缓存状态机
├── qwen25_1p5b_nmc/      # 11.4× 跨规模泛化验证：Qwen2.5-1.5B-Instruct 统一近存评估
└── verification/         # 汇总校验脚本与结果
```

## 常用文档入口

- 阶段总结报告：[docs/reports/project_progress_report.md](docs/reports/project_progress_report.md)
- 冻结结论与门禁清单：[docs/reports/frozen_conclusions.md](docs/reports/frozen_conclusions.md)
- 架构进展总览图：[docs/figures/NMC_Architecture_Progress.svg](docs/figures/NMC_Architecture_Progress.svg)
