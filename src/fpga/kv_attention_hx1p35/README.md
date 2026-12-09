# HX1P35 FPGA Handoff — Two-Partition KV Attention NMC Prototype

本目录包含面向 **HX1P35** 上板验证的自包含 **两分区长上下文 KV Attention 近存计算（NMC）** RTL、流式顶层接口、验证 Testbench 与真实 SmolLM2-135M 测试向量。

## 1. 目录结构

```text
src/fpga/kv_attention_hx1p35/
├── README.md                     # 本说明（接口协议、仿真复现、上板建议）
├── run_verilator_smoke.sh        # 一键 Verilator 自检脚本（协议 + 单元 + 4K 真实回放）
├── rtl/                          # 【推荐首版上板】基线共享倒数 RTL（4K 仿真 127,011 cyc，576/576 逐位一致）
│   ├── kv_attention_stream.sv    #   设备无关流式顶层（无文件 I/O）
│   ├── kv_shard.sv               #   单分区 KV 计算引擎（64 路复用乘法做 QK/PV + 在线 Softmax）
│   ├── kv_root.sv                #   两分区统计归并 + 每 Head 共享倒数归一化
│   ├── kv_math.sv                #   FP16/Q16/Q24 定点算术与分段插值 exp
│   └── exp_constants.svh         #   预生成的 exp 查找表常量（可由 scripts/make_exp.py 重新生成）
├── rtl_opt/                      # 【可选进阶版】流水线优化 RTL（4K 仿真 119,878 cyc，Root 616 cyc，576/576 逐位一致）
│   ├── kv_attention_stream.sv    #   同接口流式顶层
│   ├── kv_shard.sv               #   乒乓 2×768 B 缓冲 + 并行 DOT/UPDATE
│   └── kv_root.sv                #   6 级流水线 32×33/32×32 乘校正 + Radix-4 后台倒数（Root 7,723 → 616 cyc）
├── tb/
│   ├── tb_stream.sv              #   短上下文两帧连续流控 + 输出反压 + append 门控测试
│   ├── tb_reciprocal.sv          #   Root 共享倒数定向单测（576 输出，含 160 次商校正）
│   └── tb_full_replay.sv         #   真实 4K SmolLM2 回放 Testbench（经由 kv_attention_stream.sv）
├── scripts/
│   ├── make_exp.py               #   重新生成 exp_constants.svh
│   └── full_replay_tb.py         #   Testbench 包装脚本
└── vectors/
    ├── operations_4k.tar.gz      #   真实 SmolLM2-135M 第 0 层 4,096+1 token 激励（Q/K/V/append/地址与到达节拍）
    ├── operations_4k_ref_q24.csv #   576 个 Q24 参考输出（operations prompt）
    └── inventory_4k_ref_q24.csv  #   576 个 Q24 参考输出（inventory prompt）
```

## 2. 顶层接口与协议 (`rtl/kv_attention_stream.sv`)

- **模型几何**：SmolLM2-135M 第 0 层，**9 个 Q head、3 个 KV head（GQA 3:1）、head 宽 64、FP16 输入、Q24 输出**。
- **启动与帧复用**：用 `start_valid / start_ready` 启动一帧，并传入两分区各自的 token 计数；下一帧直接重新握手 `start`，无需全局复位。
- **Query 加载**：按 head 顺序灌入 **18 拍 512-bit**（每个 head 64 个 FP16 = 128 B，低半部先、高半部后）。
- **KV 写入门控**：外部写完本步新增 K/V 后发出单拍 `append_committed` 脉冲，放行两路独立有序 KV 流。
- **双路 KV 流**：每个 token 占 **12 拍 512-bit（768 B）**，顺序为 3 个 K head 后接 3 个 V head。**512-bit 是内部流接口宽度**，上板可按 HX1P35 实际内存总线宽度做宽窄转换 FIFO 分拍接入。
- **结果输出**：输出带索引的 **576 个有符号 32-bit Q24 字**（`ready / valid` 反压安全），最后一个输出被接收时锁存 `cycle_count` 并拉高单拍 `done`。

## 3. 快速自检（Verilator）

```sh
cd src/fpga/kv_attention_hx1p35
./run_verilator_smoke.sh
```

脚本会依次验证：
1. `tb_stream.sv`（短上下文双帧流控 + 反压 + append 门控）
2. `tb_reciprocal.sv`（Root 共享倒数 576/576 逐位核对）
3. `tb_full_replay.sv` + `vectors/operations_4k.tar.gz`（真实 4K SmolLM2，验证 `rtl/` 127,011 周期与 `rtl_opt/` 119,878 周期，并与 `vectors/operations_4k_ref_q24.csv` 逐位比对 576 个 Q24 输出）

## 4. HX1P35 上板与时序提示

- 仿真里的 500 MHz 仅为估算基准，**尚未做 HX1P35 综合与 STA 时序签核**。上板请按 HX1P35 实际 DSP / BRAM / 外存接口先评估首版可保留的计算并行度（当前每分区 64 路并行乘法）和可收敛频率 `Fmax`。
- 建议顺序：先用 `rtl/` + `tb_stream.sv` 风格短上下文打通握手与 576 个 Q24 回读，再接外存跑 `operations_4k.tar.gz` 的 4K 真实用例，最后按需切换 `rtl_opt/` 进一步压缩 Root 周期。
