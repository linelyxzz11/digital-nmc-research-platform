#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-/tmp/hx1p35_kv_attn_smoke}"
rm -rf "$OUT"
mkdir -p "$OUT/ops4k"

echo "=== [1/4] Baseline rtl/ stream protocol smoke test (tb_stream) ==="
verilator --binary --timing --unroll-count 128 -j 6 -I"$DIR/rtl" \
  --top-module tb_stream --Mdir "$OUT/b_stream" -o "$OUT/sim_stream" \
  "$DIR/rtl/kv_math.sv" "$DIR/rtl/kv_shard.sv" "$DIR/rtl/kv_root.sv" \
  "$DIR/rtl/kv_attention_stream.sv" "$DIR/tb/tb_stream.sv"
"$OUT/sim_stream"

echo "=== [2/4] Baseline rtl/ Root directed unit test (tb_reciprocal) ==="
verilator --binary --timing -j 6 -I"$DIR/rtl" \
  --top-module tb_reciprocal --Mdir "$OUT/b_recip" -o "$OUT/sim_recip" \
  "$DIR/rtl/kv_math.sv" "$DIR/rtl/kv_root.sv" "$DIR/tb/tb_reciprocal.sv"
"$OUT/sim_recip"

echo "=== [3/4] Baseline rtl/ real 4K SmolLM2 replay (127,011 cycles) ==="
tar -xzf "$DIR/vectors/operations_4k.tar.gz" -C "$OUT/ops4k"
verilator --binary --timing --unroll-count 128 -j 6 -I"$DIR/rtl" \
  --top-module tb --Mdir "$OUT/b_4k" -o "$OUT/sim_4k" \
  "$DIR/rtl/kv_math.sv" "$DIR/rtl/kv_shard.sv" "$DIR/rtl/kv_root.sv" \
  "$DIR/rtl/kv_attention_stream.sv" "$DIR/tb/tb_full_replay.sv"
"$OUT/sim_4k" "+CASE_DIR=$OUT/ops4k"
diff -u <(cut -d, -f1,2,4 "$DIR/vectors/operations_4k_ref_q24.csv") <(cut -d, -f1,2,4 "$OUT/ops4k/rtl_output.csv")
echo "Baseline 4K: 576/576 Q24 bit-exact PASS!"

echo "=== [4/4] Optional rtl_opt/ real 4K SmolLM2 replay (119,878 cycles) ==="
mkdir -p "$OUT/ops4k_opt"
cp "$OUT/ops4k/"*.hex "$OUT/ops4k/workload.json" "$OUT/ops4k_opt/"
verilator --binary --timing --unroll-count 128 -j 6 -I"$DIR/rtl" \
  --top-module tb --Mdir "$OUT/b_4k_opt" -o "$OUT/sim_4k_opt" \
  "$DIR/rtl/kv_math.sv" "$DIR/rtl_opt/kv_shard.sv" "$DIR/rtl_opt/kv_root.sv" \
  "$DIR/rtl_opt/kv_attention_stream.sv" "$DIR/tb/tb_full_replay.sv"
"$OUT/sim_4k_opt" "+CASE_DIR=$OUT/ops4k_opt"
diff -u <(cut -d, -f1,2,4 "$DIR/vectors/operations_4k_ref_q24.csv") <(cut -d, -f1,2,4 "$OUT/ops4k_opt/rtl_output.csv")
echo "Optimized 4K: 576/576 Q24 bit-exact PASS!"
