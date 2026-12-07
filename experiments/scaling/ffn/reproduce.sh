#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
checkpoint=$(cd "$1" && pwd)
mkdir -p "$2"
out=$(cd "$2" && pwd)
mode=${3:-pipeline-combined}
python_bin=${PYTHON:-python3}

flags=()
verify_flags=()
testbench="$here/rtl/tb.sv"
case "$mode" in
    baseline|pipeline-single) ;;
    ingress) flags+=(+LOCAL_INGRESS); verify_flags+=(--local-ingress) ;;
    pingpong) flags+=(+PINGPONG); verify_flags+=(--pingpong) ;;
    combined|pipeline-combined)
        flags+=(+LOCAL_INGRESS +PINGPONG)
        verify_flags+=(--local-ingress --pingpong)
        ;;
    *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
if [[ "$mode" == pipeline-* ]]; then
    testbench="$out/pipeline_tb.sv"
    "$python_bin" "$here/pipeline_source.py" "$here/rtl/tb.sv" "$testbench"
    flags+=(+PIPE_SOURCE)
    verify_flags+=(--staging-bytes 24)
fi

export PYTHONPATH="$repo/tools/experiments:$repo/src:$repo"
export PYTHONDONTWRITEBYTECODE=1
"$python_bin" "$repo/tools/experiments/smollm2_full_ffn_rtl.py" prepare \
    "$checkpoint" "$here/real_layer0_capture.json" "$out/reference" --reload --share-inputs
cp "$here/real_layer0_capture.json" "$out/reference/capture.json"
"$python_bin" "$here/fixture.py" "$out/reference" "$out/case"

sources=()
for file in "$here"/rtl/*.sv; do
    [[ "$file" == */tb.sv ]] || sources+=("$file")
done
verilator --binary --timing -j "${JOBS:-4}" -Wno-fatal -Wno-BLKANDNBLK \
    --Mdir "$out/build" -o "$out/sim" --top-module tb_nmc_mesh_system \
    "${sources[@]}" "$testbench" >"$out/build.log" 2>&1
"$out/sim" "+CASE_DIR=$out/case" "${flags[@]}" | tee "$out/sim.log"
grep -q 'SMOLLM2 STREAM FFN RTL PASS' "$out/sim.log"
"$python_bin" "$here/verify.py" "$checkpoint" "$out/case" "${verify_flags[@]}"
