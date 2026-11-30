# SmolLM2 layer 0 K/V projections on the 8×8 NMC mesh

Use the HuggingFaceTB/SmolLM2-135M-Instruct checkpoint at revision
`12fd25f77366fa6b3b4b768ec3050bf629380bac`. The projection experiments use
the first-layer RMS-normalized BOS embedding. Each 192×576 matrix uses a
symmetric signed INT8 scale per output row and a dynamic symmetric INT8 scale
per input vector. The accumulator is INT32.

## Reading the evidence

- The mapper starts with 28 catalogue entries. Sixteen exceed the 4096-byte
  weight bank. Each of the 12 feasible entries runs against the integer oracle
  for each projection. The NoC and compact UniNDP-adapted policies each select
  their top-ranked plan with a full-evaluation budget of one. The prior fixed
  4×8 compact tree plan provides a separate comparison.
- The RTL traces cover preloaded weights, Host input with eight outstanding
  packets, compute, reduction and completion. The numeric check reads all
  192 outputs from Root SRAM. In the raw RTL reports the inherited
  `model_cycles` and `model_input_cycles` fields describe the legacy serial
  Python loader. Use `summary.json` for window-matched timings.
- The architecture experiment holds the ROW execution model, 32 four-lane
  clusters, 32 weight banks and input policy fixed. The central array uses four
  gateways, 128-byte weight packets, 128-byte prefetch per cluster and a
  four-lane fabric. Six rows per Worker would pad to eight lanes of rows,
  exceeding bank capacity at 576 bytes per row. Both paths execute 128 rows
  then 64 rows, reload input for each batch, and concatenate the outputs.
  Cycles sum the two resident-weight transactions. Weight preload between
  transactions is outside this interval. The central wire payload includes
  padding. This experiment and the mapper experiment have distinct input and
  output contracts. Report speedups separately.
- Decode runs greedily on the CPU in FP32 using eager attention and the KV
  cache. The two paths share the same prompt and checkpoint.
  Prefill runs in floating point. Each subsequent NMC path step feeds the
  simulated K/V results back into attention. The hooks also compute the host
  linear output for comparison. Only layer 0 K/V is quantized. Each prompt
  stops on EOS or after 24 incremental steps. The independent integer
  reference checks every projection. Token agreement measures agreement with
  the reference model, not semantic accuracy or deployment throughput.

## Reproduction

From the repository root, set CHECKPOINT to a local snapshot containing the
pinned safetensors file, tokenizer and model configuration. The decode runner
used torch 2.15.0, transformers 4.57.6, NumPy and CPU inference. The RTL stage
requires Icarus Verilog and vvp.

```sh
OUT=/tmp/smollm2-kv-reproduction
mkdir -p "$OUT"
python tools/experiments/smollm2_campaign.py mapper "$CHECKPOINT/model.safetensors" "$OUT"
python tools/experiments/smollm2_campaign.py architecture "$CHECKPOINT/model.safetensors" "$OUT"
python tools/experiments/smollm2_campaign.py rtl "$CHECKPOINT/model.safetensors" "$OUT"
python tools/experiments/smollm2_decode.py "$CHECKPOINT" "$OUT/decode.json"
```
