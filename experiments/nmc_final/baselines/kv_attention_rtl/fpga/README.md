# Two-partition attention FPGA integration point

`kv_attention_stream.sv` is a device-independent hardware top. Start
a frame with start ready/valid. Load 18 query beats of 512 bits in
head order, low half then high half. An append-completion pulse
permits both independent ordered KV streams to run. Each position
uses 12 beats, grouped as three K heads then three V heads. Output is
an indexed stream of 576 signed Q24 words. The cycle counter latches
at the last accepted output and done pulses for one clock. The next
frame uses start rather than global reset.

The top has no file I/O. The board project needs a device part,
clock constraints, ordered KV DMA or FIFOs, and the memory/host
bridge to generate append completion. The 512-bit ports are internal
stream widths. A narrower board bus can be adapted once the board
is known. The existing Ramulator source timing and input fixtures
remain part of the testbench.

Verilator checked two consecutive frames with distinct numerical
outputs, append gating and output backpressure. The two real 4K
replays through the new top match the original RTL's output words
and cycle stamps byte-for-byte. The normal run completes in 171,138
simulation cycles and the backpressure case in 171,709 cycles.
The logs are preserved next to the source.

For local protocol regression, run from the attention source directory.

```sh
python3 make_exp.py > "$OUT/exp_constants.svh"
verilator --binary --timing --unroll-count 128 -I"$OUT" \
  --Mdir "$OUT/build" -o "$OUT/sim" --top-module tb_stream \
  kv_math.sv kv_shard.sv kv_root.sv fpga/kv_attention_stream.sv fpga/tb_stream.sv
"$OUT/sim"
```

For the 4K regression, generate `tb_full.sv` with
`python3 fpga/full_replay_tb.py tb.sv "$OUT/tb_full.sv"`. Select the
`tb` module with the same design sources, replace `tb_stream.sv`
with the generated testbench, then use the real stimuli and flags
in the parent README. Board timing and resource utilization require
synthesis and placement on the target part.
