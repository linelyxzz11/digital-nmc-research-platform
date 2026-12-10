"""Check all attention heads and reconcile RTL timing with the prior baseline."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

NS_PER_CYCLE = 2
SCRATCH_BYTES = 512 * 1024


def read(path):
    return json.loads(path.read_text())


def verify(case, baseline):
    metadata = read(case / "workload.json")
    captures = read(baseline["numerical"])
    prompt = next(entry for entry in captures["results"]
                  if entry["family"] == metadata["family"] and entry["prefill_tokens"] == 4096)
    assert prompt["prompt_sha256"] == metadata["prompt_sha256"]
    assert prompt["first_token"] == metadata["decode_token"]
    assert metadata["dram"]["peak_outstanding"] == 8
    assert metadata["append_writes"] == 12 and metadata["cold_reads"] == 45060

    text = (case / "rtl.log").read_text()
    assert "ATTENTION RTL PASS" in text and "METRICS " in text
    line = next(line for line in text.splitlines() if line.startswith("METRICS "))
    phases = {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", line)}
    with (case / "rtl_output.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 9 * 64
    assert [(int(r["head"]), int(r["lane"])) for r in rows] == [
        (head, lane) for head in range(9) for lane in range(64)
    ]
    actual = np.array([int(r["value_q24"]) for r in rows]).reshape(9,64)/2**24
    ref = np.load(case / "reference.npy", allow_pickle=False)
    error = actual-ref
    absolute = float(np.max(np.abs(error)))
    relative = float(np.linalg.norm(error) / np.linalg.norm(ref))
    assert absolute < 1e-4 and relative < 1e-3
    assert phases["last_output"] + 1 == phases["cycles"]
    assert int(rows[0]["cycle"]) == phases["first_output"]
    assert int(rows[-1]["cycle"]) == phases["last_output"]
    assert phases["compute0"] == 2048 * 18 and phases["compute1"] == 2049 * 18
    assert phases["cycles"] > phases["first_output"] > max(phases["done0"],phases["done1"])
    assert min(phases["done0"],phases["done1"]) >= metadata["append_done_cycle"]
    assert phases["max_staged_bytes"] <= SCRATCH_BYTES

    us = phases["cycles"] * NS_PER_CYCLE / 1000
    return dict(
        workload=metadata, verified_values=576, max_abs_error=absolute, relative_l2_error=relative,
        max_abs_per_head=np.max(np.abs(error),axis=1).tolist(),
        rtl=phases, last_shard_done_cycles=max(phases["done0"],phases["done1"]),
        merge_divide_and_delivery_cycles=phases["cycles"]-max(phases["done0"],phases["done1"]),
        modeled_us_at_500_mhz=us,
        ratio_vs_central_model_lower_bound=baseline["ns"]/1000/us,
        meets_1_5x_cycle_budget=us <= baseline["ns"]/1500,
    )


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "numerical", "dram_stats", "normal", "stress", "out"):
        p.add_argument(name,type=Path)
    p.add_argument("--same-input-stress", type=Path, required=True)
    options=p.parse_args()
    stats=options.dram_stats.read_text()
    for key, count in (("total_num_read_requests",45060),("num_read_reqs_served",45060),
                       ("total_num_write_requests",12),("num_write_reqs_served",12)):
        assert int(re.search(rf"^\s*{key}: (\d+)$",stats,re.M).group(1))==count
    bank=read(options.bank)
    control=next(row for row in bank["runs"] if row["layout"]=="page_interleaved"
                 and row["shards"]==2 and row["window"]==8)
    baseline=dict(ns=control["fastest_central_ns_same_window"],numerical=options.numerical)
    a,b=[verify(case,baseline) for case in (options.normal, options.stress)]
    assert a["last_shard_done_cycles"]==b["last_shard_done_cycles"]
    c=verify(options.same_input_stress,baseline)
    assert a["workload"] == c["workload"]
    def payload(case):
        with (case / "rtl_output.csv").open() as stream:
            return [row["value_q24"] for row in csv.DictReader(stream)]
    assert payload(options.normal) == payload(options.same_input_stress)
    stalls=c["rtl"]["cycles"]-a["rtl"]["cycles"]
    assert stalls>0 and c["last_shard_done_cycles"]==a["last_shard_done_cycles"]
    data=dict(
        stage="Single-layer real 4096-prompt-token SmolLM2 attention",
        baseline_us=baseline["ns"]/1000,
        budget_1_5x_us=baseline["ns"]/1500,
        precision=("FP16 input data, exact binary16 products accumulated in wide fixed point, "
                   "Q16 score, interpolated Q24 exp, Q24 numerator and result. Numerical oracle is FP64."),
        boundary=("RTL QK/online softmax/PV and merge, Ramulator DDR4 completion replay including append, "
                  "cycle-counted shared link. 500 MHz assumed, no post-route timing."),
        normal=a, second_prompt_with_output_backpressure=b,
        same_input_backpressure=c, bit_exact_with_output_backpressure=True,
        output_stall_cycles=stalls,
    )
    options.out.write_text(json.dumps(data,indent=2)+"\n")
    print("verified",a["modeled_us_at_500_mhz"],b["modeled_us_at_500_mhz"],stalls,
          a["max_abs_error"],b["max_abs_error"])


if __name__=="__main__":
    main()
