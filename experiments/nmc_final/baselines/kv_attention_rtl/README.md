# Single-layer real 4K KV attention RTL

This experiment drives two RTL partitions with post-RoPE Q/K/V
captured from the pinned SmolLM2-135M-Instruct checkpoint
`12fd25f77366fa6b3b4b768ec3050bf629380bac`. The 4,096-token prefill
and one cached decode step yield a 4,097-position attention input.
The existing two-partition, 4 KiB page-interleaved, eight-outstanding
layout from the Bank validation supplies the matching address stream.

## Timing boundary

- The fixed 4 GB/s link first sends two copies of the FP16 Q and
  768 bytes of new FP16 K/V. The testbench assembles the new value over
  twelve 64-byte beats. Both partitions start only after it is visible.
- The Ramulator External frontend runs twelve DDR4 writes to the
  append row before issuing the 45,060 one-layer cold reads. The
  Ramulator write callback denotes WR issue. The replay therefore
  charges another nCWL + nBL + nWR (25 DRAM cycles) before use. The
  documented warm-capacity quota of 341 cache positions is maintained.
- A testbench converts the DRAM callbacks into 500 MHz beat deadlines.
  It tracks returned but unconsumed cold bytes and the two active
  768-byte buffers against the existing 512 KiB scratch allocation.
  Full vector fixtures are the simulation backing store.
- Each shard reuses 64 multiplier lanes between its QK and PV cycles.
  The QK dot starts from exact FP16 mantissa products and wide integer
  accumulation. Scores use Q16. The online exponential is interpolated
  in Q24, and each shard retains its maximum, denominator, and
  unnormalized value vector. A two-input RTL root merges the statistics
  and normalizes with one restoring-divider lane. The final result
  handshake transfers one 32-bit Q24 word. All 576 words are checked
  against a dense FP64 oracle with the same FP16 input data.
- The benchmark reports request start through the last output handshake.
  A stress case holds off the receiver for four cycles in each
  thirteen-cycle period and checks that blocked output stays stable.
  Repeating an identical input with and without stalls checks output bits.

The RTL uses fixed-point softmax and normalization internally. The
earlier software oracle uses floating-point arithmetic. The comparison
uses the centralized link-bound estimate (722.016 microseconds per layer)
with the same cache allocation. The DDR4 controller and shared link are
replayed/modeled, and no 500 MHz FPGA placement or timing is asserted.

## Results

| Case | RTL cycles | Time at assumed 500 MHz | Maximum absolute error |
|---|---:|---:|---:|
| Operations prompt | 171,138 | 342.276 µs | 6.446 × 10⁻⁶ |
| Inventory prompt, output stalls | 171,709 | 343.418 µs | 5.538 × 10⁻⁶ |
| Operations prompt, output stalls | 171,709 | 343.418 µs | 6.446 × 10⁻⁶ |

The operations pair returns identical Q24 words under receiver stalls.
The normal critical path reaches completion of the two shards at
119,288 cycles. Root merge, normalization, and return take another
51,850 cycles. Modeled staging peaks at 106,368 bytes including
the active scratch buffers. The comparison clears the 481.344 µs
limit at an assumed 500 MHz. The centralized estimate divided by
the normal RTL time is 2.11.

Raw logs, output words, and the DRAM command counters are under
`evidence`. Numeric and timing summaries are in `results.json`.

## Reproduction

Set `RAMULATOR` to the pinned C++ library from the Bank validation,
`TRACE` to its `page_interleaved_2_w8/trace.txt`,
`BANK` to that experiment directory, `SW` to the earlier attention
directory, and `CHECKPOINT` to the pinned local checkpoint. Use that
checkpoint's Python environment and an output directory without spaces.

```sh
clang++ -std=c++20 -O2 -I"$RAMULATOR/src" -I"$RAMULATOR/ext/fmt/include" \
  replay_with_append.cpp -L"$RAMULATOR" -lramulator \
  -Wl,-rpath,"$RAMULATOR" -o "$OUT/replay"
"$OUT/replay" "$BANK/ddr4_config.json" "$TRACE" 2 8 \
  "$OUT/dram.csv" "$OUT/dram_stats.yaml" > "$OUT/dram.json"
python make_exp.py > "$OUT/exp_constants.svh"
verilator --binary --timing --unroll-count 128 -j 6 -I"$OUT" --top-module tb \
  --Mdir "$OUT/build" -o "$OUT/sim" kv_math.sv kv_shard.sv kv_root.sv tb.sv
PYTHONPATH="$SW" python prepare.py "$CHECKPOINT" "$TRACE" "$OUT/dram.csv" \
  "$OUT/dram.json" "$OUT/operations"
PYTHONPATH="$SW" python prepare.py "$CHECKPOINT" "$TRACE" "$OUT/dram.csv" \
  "$OUT/dram.json" "$OUT/inventory" --family inventory
cp -r "$OUT/operations" "$OUT/operations_stress"
"$OUT/sim" "+CASE_DIR=$OUT/operations" > "$OUT/operations/rtl.log"
"$OUT/sim" "+CASE_DIR=$OUT/inventory" +STRESS > "$OUT/inventory/rtl.log"
"$OUT/sim" "+CASE_DIR=$OUT/operations_stress" +STRESS > "$OUT/operations_stress/rtl.log"
python verify.py "$BANK/results.json" "$SW/results.json" "$OUT/dram_stats.yaml" \
  "$OUT/operations" "$OUT/inventory" results.json \
  --same-input-stress "$OUT/operations_stress"
```
