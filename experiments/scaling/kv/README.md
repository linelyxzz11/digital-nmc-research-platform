# SmolLM2 KV-cache attention locality experiment

## Workload and numerical check

The pinned SmolLM2-135M-Instruct checkpoint is
`12fd25f77366fa6b3b4b768ec3050bf629380bac`. The safetensors SHA-256 is
`5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`.
The workload is single-request cached decoding after prefilling
1,024, 2,048, or 4,096 tokens from each of two reusable log prompts.
The evaluated attention lengths include the additional decode token.
Actual Q, K and V tensors are captured after RoPE and the cache update.
Both implementations store Q/K/V in FP16 and compute in FP32. All 180
matched-input attention layers are checked against dense FP64.
Each layer has nine query heads, three KV heads and a head width of 64.
Separate 30-layer forwards also record the next token and logit drift.

The centralized implementation is a Gemmini-style baseline with
double-bufferable 256-position tiles, online softmax and grouped
reuse of each K/V head. The bank-side implementation splits the same
sequence over eight partitions. Each returns its local maximum,
softmax denominator and unnormalized value vector for each query head.
A pairwise merge rescales both denominators and vectors to the same
running maximum.

## Traffic and timing model

The total 8 MiB SRAM budget permits up to 7.5 MiB of persistent KV
across all 30 layers while reserving 0.5 MiB of scratch. Both arms
also have the 256 MiB attention DRAM budget and 128 MACs. For the
7.5 MiB allocation each arm can retain 341 cached token positions per
layer. A cold-cache control is included in the raw data.

The shared host-facing link is fixed at 4 GB/s. The bank-facing
aggregate bandwidth is the same in both arms and swept across 4,
8 and 16 GB/s. The centralized array can overlap direct DMA and
compute and reads each distinct cold KV element once. The bank-side
array still reads the same cold KV bytes from DRAM, but sends only
Q, KV append data and local softmax statistics across the shared
link. The model conservatively counts eight copies of Q on that
link. The most recent K/V can be consumed without reading it back
from DRAM. Its write is charged.

For centralized attention, ideal memory and MAC phases overlap;
query, append and output control bytes have their own link service.
The bank-side model charges query and summary link service in
addition to the shared aggregate bank-memory and MAC phase. Both
omit exponent/merge compute timing, arbitration, refresh, host
dispatch, and model operators outside attention. The timing values
are idealized attention-only estimates at 500 MHz. The numerical
runs use software replay, and the Gemmini-style dataflow has not
been mapped to the Gemmini RTL in this experiment.

In the 4,096-token workload with 7.5 MiB KV allocation, central
traffic across the shared link is 82.63 MiB per decoded token,
compared with 0.83 MiB for the eight-shard model. The shared-link
traffic reduction is 99.0%. At a common bank-facing bandwidth
of 4 GB/s this translates into no latency advantage. At a common
bank-facing bandwidth of 8 GB/s the modeled attention-only time
is 21.66 ms for centralized and 11.03 ms for bank-side execution.
The calculated speedup relies on placing the compute on the memory
side of the 4 GB/s link. Logical partitioning on the host side of
that link does not change the K/V transfer requirement.

## Reproduction

Set up Python and the pinned checkpoint using the [handoff](../../../docs/scaling_handoff.md). Run this command from the KV experiment directory.

```sh
OPENBLAS_NUM_THREADS=2 python benchmark.py "$CHECKPOINT" results.json
```

`results.json` records individual layer deviations and all bandwidth
and cache scenarios. `timing.csv` provides a flattened copy of the
paired analytical results.
