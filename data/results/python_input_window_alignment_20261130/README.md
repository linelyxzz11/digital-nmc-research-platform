# Python 与 RTL 输入窗口对齐

以 [完整 GEMV RTL 实验](../full_gemv_input_window_20261129/) 保存的证据为准。使用同一 W、x、冻结计划和 8×8 Mesh，Python 独立执行输入加载及 GEMV。

| 核对项 | 结果 |
|---|---:|
| 主用例 / 额外回归 | 12 / 4 |
| 输入阶段（含复位前后各一次） | 17 个逐周期一致 |
| Host 发包、ACK、在途数 | 2,862 个事件逐项一致 |
| 输入期间 NoC 交付的写包和 ACK flit | 4,293 个，周期、节点、类型和内容一致 |
| 最终输出 | 16 个用例与 RTL、Golden 一致 |
| 主用例 kernel 差异 | Python 比 RTL 少 5–6 周期 |
| 固定方案排名 | 6 对一致 |

8 包窗口下的整任务对照如下。各行的 Python 输入周期和 RTL 完全一致，剩余周期差异来自 kernel 模型。

| GEMV | 固定计划 | 输入周期 | Python 总周期 | RTL 总周期 |
|---|---|---:|---:|---:|
| 161×97 | unindp-compact | 311 | 603 | 609 |
| 161×97 | noc-v04 | 277 | 626 | 631 |
| 251×127 | unindp-compact | 395 | 800 | 806 |
| 251×127 | noc-v04 | 353 | 973 | 978 |

## 输入时序

Host 按既有顺序发送 4 字节写包，由匹配的 ACK 释放窗口槽位。NI 入队隔一拍才能向 Router 传输，Router 输入按时钟沿前的 FIFO 占用判断可写。每个 Tile 一次只服务一个写包。包尾交付后经历 SRAM 请求、四个字节写入时隙（含尾部屏蔽 Lane）、响应和 ACK 入队。最后一笔 ACK 到达后，按 RTL 测试台的任务启动边界结束输入阶段。输入完成后的 Router 轮询状态延续到 kernel。

`run_grid(plan, W, x, input_window=8)` 启用该时序，另加 `trace_input=True` 记录 Host 和 NoC 事件。省略 `input_window` 时仍用历史功能提交模型，原 Mapper 的搜索评分也沿用原来的输入代价。复位用例分别对照两个输入阶段并验证重放输出，Python 将重放视为一笔新的事务。本轮的 RTL 窗口来自实验 Host 驱动。权重预载和最终 Host SRAM 读回均位于计时窗口之外。

## 复现

```bash
python -B tools/experiments/compare_input_window.py \
  --rtl-evidence data/results/full_gemv_input_window_20261129/rtl_evidence.tar.gz \
  --output-dir dump/python_input_window_alignment
```

检查直接读取已保存的 RTL 证据和独立生成的 Python 结果，无需重跑 RTL。输入周期、逐包事件、数值或固定计划排名出现差异时退出并报告首个不匹配。逐项周期在 [comparison.csv](comparison.csv)，输入和源码哈希及配对差距在 [provenance.json](provenance.json)。
