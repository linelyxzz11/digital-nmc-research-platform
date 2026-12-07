# Real SmolLM2 FFN RTL scaling starting point

The reference is the complete layer-0 W8A8 FFN on an 8×8 Mesh with
32 active Workers, 4 MACs per Worker, 32 KiB of weight SRAM per Worker,
a shared 8 B/cycle supply cap, and 25 Gate/Up/Down bands. The 4 GB/s
interpretation assumes 500 MHz. The experiment checks all 3,648 INT32
results, as well as packets, Root writes, and ACKs. SwiGLU is computed
in the reference path and used to check the Down input. It is a host
operation in this experiment.

## Reproduce the 32-Worker point

Download the HuggingFaceTB/SmolLM2-135M-Instruct checkpoint at revision
`12fd25f77366fa6b3b4b768ec3050bf629380bac`. Use NumPy and the existing
project Python environment, and have Verilator 5 and a C++ toolchain
available. The checkpoint directory contains `model.safetensors`,
the configuration and tokenizer. Use a fresh output directory without
spaces or non-ASCII path components.

```bash
PYTHON=python3 JOBS=4 bash experiments/scaling/ffn/reproduce.sh "$CHECKPOINT" \
  /tmp/nmc-ffn-32-pipeline pipeline-combined
```

The script prepares the real activation fixture, compiles the checked-in
RTL, runs the simulator and invokes the golden verifier.
Other modes are `baseline`, `ingress`, `pingpong`, `combined`, and
`pipeline-single`. The pipeline and previous feeding schedules are
modeled in the testbench. A DMA controller or external DRAM PHY is
outside this RTL scope.

| Published 32-Worker mode | Full FFN cycles |
|---|---:|
| Single ingress, previous feeding | 579,190 |
| Local ingress + ping-pong, previous feeding | 542,266 |
| Single ingress, pipelined feeding | 485,803 |
| Local ingress + ping-pong, pipelined feeding | 413,279 |

See [the previous feeder comparison](results/comparison.json),
[the pipelined feeder comparison](results/source_pipeline_comparison.json)
and [module synthesis](results/mapped_resources.json). The exact
integrated RTL is in [rtl](rtl/). The public model supplies the weights,
and [the cached decode inputs](real_layer0_capture.json) are bundled.

For a Worker sweep, start with the [handoff](../../../docs/scaling_handoff.md),
then review the [testbench](rtl/tb.sv) and
[FFN phase and mapping generator](../../../tools/experiments/smollm2_full_ffn_rtl.py).
This package reproduces the 32-Worker anchor. The new Worker sweep
requires parameterizing the mapper, active Worker mask and verification
assumptions together.
