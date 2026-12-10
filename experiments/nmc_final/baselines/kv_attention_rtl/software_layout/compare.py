"""Compare software KV address layouts with the same FPGA RTL and FP16 input."""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from prepare import timing


FIXTURES = ("q.hex", "kv0.hex", "kv1.hex", "append.hex", "reference.npy", "workload.json")


def simulate(args, name):
    case = args.run / name
    case.mkdir()
    trace = args.traces / f"{name}_2_w8" / "trace.txt"
    callbacks, dram_stats, metadata = (
        case / f for f in ("dram.csv", "dram_stats.yaml", "dram.json")
    )
    with metadata.open("w") as stream:
        subprocess.run([args.replay, args.config, trace, "2", "8", callbacks, dram_stats],
                       stdout=stream, check=True)
    deadlines, arrivals, status, append = timing(trace, callbacks, metadata)
    for f in FIXTURES:
        (case / f).symlink_to((args.fixture / f).resolve())
    for sid, values in enumerate(deadlines):
        np.savetxt(case / f"ready{sid}.hex", values.ravel(), fmt="%08x")
    np.savetxt(case / "arrivals.hex", arrivals, fmt="%08x")
    (case / "config.hex").write_text(f"{append:08x}\n")
    run = subprocess.run([args.sim, f"+CASE_DIR={case}"], capture_output=True, text=True, check=True)
    assert "ATTENTION RTL PASS" in run.stdout
    line = next(s for s in run.stdout.splitlines() if s.startswith("METRICS "))
    metrics = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
    with (case / "rtl_output.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(int(row["head"]), int(row["lane"])) for row in rows] == [
        (head, lane) for head in range(9) for lane in range(64)
    ]
    fixed = [int(row["value_q24"]) for row in rows]
    value = np.reshape(fixed, (9, 64)) / 2**24
    reference = np.load(args.fixture / "reference.npy", allow_pickle=False)
    assert np.max(np.abs(value - reference)) < 1e-4
    assert status["completed_reads"] == 45060 and status["peak_outstanding"] == 8
    (case / "rtl.log").write_text(run.stdout)
    return dict(rtl=metrics, modeled_us_at_500_mhz=metrics["cycles"]/500,
                dram=status, last_cold_read_cycle=max(arrivals), verified_words=len(fixed)), fixed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("replay", "config", "traces", "sim", "fixture", "run", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.run.mkdir()
    contiguous, a = simulate(args, "contiguous")
    striped, b = simulate(args, "page_interleaved")
    assert a == b
    cycles0, cycles1 = (r["rtl"]["cycles"] for r in (contiguous, striped))
    result = dict(
        scope="Real layer-0 4096-token SmolLM2, 2 partitions, 8 global read credits. Same RTL with Ramulator DDR including KV append. Only the software placement of the same KV pages varies.",
        contiguous=contiguous, page_interleaved=striped,
        bit_exact_between_layouts=True, saved_cycles=cycles0-cycles1,
        cycle_reduction_percent=100*(1-cycles1/cycles0),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(cycles0, cycles1, result["cycle_reduction_percent"])


if __name__ == "__main__":
    main()
