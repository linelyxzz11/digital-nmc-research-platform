# 完整 GEMV RTL 输入窗口实验

本轮在原有 64 Tile Mesh RTL 中完整执行 GEMV，比较 Host 最多允许 1、4、8 个输入请求在途。两个形状各使用 unindp-compact 和 noc-v04 两个固定计划，共 12 个主用例。另以 8 包窗口执行 signed tail/high-ID 两例、结果反压和计算中复位四个回归。

## 规格与验收

- seed 固定为 20261031。复用原 W/x、Plan 哈希、四 Lane MAC、W/X/Y SRAM、NI、Router 和归约模块。
- 输入阶段结束后，真实 MAC 执行、结果经网络传输与归约，Root0 提交全部输出。随后等待 Done、所有 LocalDone 和网络 idle。
- 核对独立 INT32 Golden、SRAM 输出地址/数值、Root 提交覆盖、完整 Packet/ACK/Done 多重集，以及 Router/NI/RX 占用和停顿字段稳定。
- 观测 send/ACK 并断言 Host 在途数不超过窗口，所有输入回执均唯一且完整匹配。
- 四个窗口 1 主用例的输入、kernel 和总周期必须逐项精确复现历史记录。
- 12 个主用例和 4 个额外回归全部通过。既有 RTL runner 的 3 项 pytest 通过。

## 完整任务周期

| GEMV | 映射 | 窗口 | 输入加载 | kernel/归约/完成 | 总周期 |
|---|---|---:|---:|---:|---:|
| 161×97 | noc-v04 | 1 | 2021 | 354 | 2375 |
| 161×97 | unindp-compact | 1 | 2313 | 298 | 2611 |
| 161×97 | noc-v04 | 4 | 519 | 354 | 873 |
| 161×97 | unindp-compact | 4 | 595 | 298 | 893 |
| 161×97 | noc-v04 | 8 | 277 | 354 | 631 |
| 161×97 | unindp-compact | 8 | 311 | 298 | 609 |
| 251×127 | noc-v04 | 1 | 2593 | 625 | 3218 |
| 251×127 | unindp-compact | 1 | 2969 | 411 | 3380 |
| 251×127 | noc-v04 | 4 | 663 | 625 | 1288 |
| 251×127 | unindp-compact | 4 | 759 | 411 | 1170 |
| 251×127 | noc-v04 | 8 | 353 | 625 | 978 |
| 251×127 | unindp-compact | 8 | 395 | 411 | 806 |

## 固定计划之间的排名

速度比为基线总周期除以 noc-v04 总周期。

| GEMV | 窗口 | 基线总周期 | noc-v04 总周期 | noc-v04 速度比 | 较快计划 |
|---|---:|---:|---:|---:|---|
| 161×97 | 1 | 2611 | 2375 | 1.0994× | noc-v04 |
| 251×127 | 1 | 3380 | 3218 | 1.0503× | noc-v04 |
| 161×97 | 4 | 893 | 873 | 1.0229× | noc-v04 |
| 251×127 | 4 | 1170 | 1288 | 0.9084× | unindp-compact |
| 161×97 | 8 | 609 | 631 | 0.9651× | unindp-compact |
| 251×127 | 8 | 806 | 978 | 0.8241× | unindp-compact |

输入协议变化后，应使用新的完整任务周期评价已有计划，并重新校准 mapper 的输入成本。本轮的排名仅覆盖表中的两个固定计划。

## 计时范围与后续

权重和配置通过原 sideband 预加载，初始化墙钟时间保留在仿真日志和运行耗时中，硬件任务计时仍采用原驻留权重边界。kernel 包含计算、通信、归约、完成和排空。Host 经 SRAM 接口读回结果发生在该计时窗口之后。Root0 与 Host 同址。

新窗口由实验 testbench 的 Host 驱动器实现。生产 Tile/Router/NI/归约 RTL 的哈希保持一致。正式 Host 控制器仍需实现并验证在途跟踪与错误恢复。

现有 Python run_grid 保留逐包 ACK 协议，用作原有数值与历史元数据参考。此次窗口 RTL 的周期为真实测量值，后续应把相同窗口与 SRAM 服务规则校准到 Python。

4096×4096 的既有分批数值验证与本轮小形状 RTL 实验分别记录。4096 的权重搬入、跨批累加、最终输出交付计时仍需定义并实现。本轮数据也独立于 128×128、128×512、256×512 的 NMC/集中计算 Python 对照。

## 复现

```bash
python -B tools/experiments/full_gemv_input_window.py --output-dir dump/full_gemv_input_window_recheck
```

需要项目 Python 依赖以及 PATH 中的 iverilog、vvp、verilator。选择新的输出目录。

- summary.csv / results.json 保存 12 个主用例的测量值。
- paired.csv / comparisons.json 保存同形状、同窗口的固定计划比较。
- regressions.json 保存额外四例的完整检查结果。
- rtl_evidence.tar.gz 保存全部工作负载、计划、权重与输入配置、逐包事件、Root 写回、SRAM 结果、Golden 检查、观测计数、仿真日志和生成的 testbench。
- provenance.json 保存源代码、脚本、历史证据和生成 testbench 的哈希、基点 commit 及运行时间。
