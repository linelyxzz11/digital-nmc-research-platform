# Shared reciprocal in the attention Root

Each attention head has one softmax denominator and 64 output components. The original Root performed a restoring division for each component. This Root computes one reciprocal per head and uses a shared limb multiplier to estimate and correct all 64 quotients. The stream interface and output encoding stay the same.

For merged Q24 denominator `D` and signed numerator `N`, define `X = abs(N) << 24` and `R = floor(2^88 / D)`. A nonempty softmax includes a weight of one, so `D >= 2^24` and `R` fits in 65 bits. Since `0 <= X < 2^88`, `floor(X * R / 2^88)` is either the exact unsigned quotient `floor(X / D)` or one below it. The RTL increments the estimate if `(estimate + 1) * D <= X`, then restores the sign and returns the same low 32 bits as the original divider. This scope uses the original nonempty two-partition attention interface.

## Results

The replays use real SmolLM2 layer-0 queries after a 4,096-token prompt. Both designs use two partitions, eight read credits, interleaved 4 KiB KV pages, and the same replayed DDR4 completion schedule, including KV append.

| Case | Original cycles | Shared reciprocal cycles | Cycle reduction |
|---|---:|---:|---:|
| Operations | 171,138 | 127,011 | 25.78% |
| Inventory with output backpressure | 171,709 | 127,587 | 25.70% |
| Operations with output backpressure | 171,709 | 127,587 | 25.70% |

All 576 Q24 outputs per replay match the original divider bit for bit. The directed test checked 576 outputs, including 160 quotient corrections. Two consecutive frames using the existing stream protocol test also passed. In the normal replay, both shards finish by cycle 119,288. The Root and result delivery decrease from 51,850 to 7,723 cycles. Combined with the earlier page-interleaving change, task cycles decrease from 198,411 to 127,011 (35.99%). The 254.022 µs conversion assumes 500 MHz. FPGA timing closure and resource utilization remain unmeasured.

## Reproduction

Use the attention parent directory as the working directory. Prepare the three case directories as described in its README. Build the streaming replay with the reciprocal module selected.

```sh
python3 make_exp.py > "$OUT/exp_constants.svh"
python3 fpga/full_replay_tb.py tb.sv "$OUT/tb_full.sv"
verilator --binary --timing --unroll-count 128 -j 6 -I"$OUT" \
  --top-module tb --Mdir "$OUT/reciprocal_build" -o "$OUT/reciprocal_sim" \
  kv_math.sv kv_shard.sv reciprocal/kv_root.sv fpga/kv_attention_stream.sv "$OUT/tb_full.sv"
"$OUT/reciprocal_sim" "+CASE_DIR=$OUT/operations" > "$OUT/operations/rtl.log"
"$OUT/reciprocal_sim" "+CASE_DIR=$OUT/inventory" +STRESS > "$OUT/inventory/rtl.log"
"$OUT/reciprocal_sim" "+CASE_DIR=$OUT/operations_stress" +STRESS > "$OUT/operations_stress/rtl.log"
python3 reciprocal/compare.py "$OUT" -o "$OUT/reciprocal_results.json"

verilator --binary --timing -j 6 -I"$OUT" --top-module tb_reciprocal \
  --Mdir "$OUT/reciprocal_unit_build" -o "$OUT/reciprocal_unit_sim" \
  kv_math.sv reciprocal/kv_root.sv reciprocal/tb_reciprocal.sv
"$OUT/reciprocal_unit_sim"
```
