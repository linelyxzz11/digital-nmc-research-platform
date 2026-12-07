# FFN 和 KV Cache scaling 交接

从 FFN 和 KV 两个目录的 README 开始。两条实验各自跑，先复现基准点，再调整并行度。模型统一使用 SmolLM2-135M-Instruct，checkpoint revision 为 `12fd25f77366fa6b3b4b768ec3050bf629380bac`。从 [固定版本的 checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) 下载权重、配置和 tokenizer 到同一目录，再将 `CHECKPOINT` 指向该目录。

## 环境

从仓库根目录执行。FFN 还需要 Verilator 5 和 C++ 工具链。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy torch 'transformers==4.57.6' safetensors
```

参考运行使用 Python 3.13.14、NumPy 2.5.5、PyTorch 2.15.0、Transformers 4.57.6 和 Safetensors 0.8.0。

## FFN 硬件并行度

1. 阅读 [FFN README](../experiments/scaling/ffn/README.md) 并复现 32 Worker、分区入口、双缓冲和流水供数的 **413,279 RTL 周期**。
2. 阅读 [分块与映射](../tools/experiments/smollm2_full_ffn_rtl.py) 和 [RTL 测试台](../experiments/scaling/ffn/rtl/tb.sv)。当前固定 Worker mask、分块和网关。变更 Worker 数时，同步生成相应的配置、报文和掩码。若权重分块数改变，更新 fixture 与 verifier 的分块校验。
3. 初扫用 8、16、32 个活跃 Worker。固定同一真实 layer-0 FFN、8×8 物理 Mesh、每 Worker 4 个 INT8 MAC、8 MiB SRAM 预算、4 GB/s 总供数上限、W8A8 和供数流水策略。在每个点报告活跃 Bank、分块和实际字节数。
4. 提交每个配置的完整任务周期、计算与归约周期、权重暴露等待、激活和回读周期、权重 flit-hop，以及 3,648 个 INT32 结果的校验状态。给出第一个收益趋平的区间和对应计数器。

## KV Cache 硬件并行度

1. 阅读 [KV README](../experiments/scaling/kv/README.md) 和 [attention 脚本](../experiments/scaling/kv/benchmark.py)。源数据来自真实 SmolLM2 解码，Gemmini 式集中阵列和 Bank 侧方案目前是数据流和时延模型。
2. 先复现 4,096 token 的两条模型路径。固定 batch=1、FP16 KV 与 FP32 计算、4 GB/s 共享链路、8 MiB SRAM 上限和同一缓存预留。分别在 **4 GB/s 与 8 GB/s 的 Bank 侧总带宽**下扫 8、16、32 个活跃 Worker。在一次扫点内保持总带宽固定。每个 Worker 的 MAC 数固定，每个点的集中基线使用相同总 MAC 数。
3. 显式记录 Worker 数、每 Worker 的 MAC 数与 KV 分片数的对应关系。现有脚本的 8 个分片和 128 MAC 是基准配置，单独改变分片数属于另一组实验。
4. 提交共享链路字节数、Bank 侧读取量、局部 attention 和统计量合并开销、attention 总周期以及逐层数值校验。时延数据注明使用的模型和未计入的开销。

如果后续把 KV 流程接入 RTL，保留这组软件数值结果作参考。现有 FFN RTL 提供 Mesh、Bank、归约和流控结构。
