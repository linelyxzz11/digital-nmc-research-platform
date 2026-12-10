"""Compare real attention replays with the original divider."""
import argparse
import csv
import json
from pathlib import Path
import re


def read_run(log, output):
    log_text = log.read_text()
    assert "ATTENTION RTL PASS" in log_text, log
    metrics_line = next(line for line in log_text.splitlines() if line.startswith("METRICS "))
    metrics = {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", metrics_line)}
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(int(row["head"]), int(row["lane"])) for row in rows] == [
        (head, lane) for head in range(9) for lane in range(64)
    ], output
    cycles = [int(row["cycle"]) for row in rows]
    assert cycles == sorted(set(cycles)), output
    assert cycles[0] == metrics["first_output"], output
    assert cycles[-1] == metrics["last_output"] == metrics["cycles"] - 1, output
    return metrics, [int(row["value_q24"]) for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_dir", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    attention = Path(__file__).resolve().parents[1]
    original_results = json.loads((attention / "results.json").read_text())
    unchanged_metrics = ("done0", "done1", "max_staged_bytes", "compute0", "compute1", "wait0", "wait1")
    cases = {}
    payloads = {}
    for name in ("operations", "inventory", "operations_stress"):
        original, reference = read_run(attention / "evidence" / f"{name}_rtl.log",
                                       attention / "evidence" / f"{name}_outputs.csv")
        replay = args.replay_dir / name
        optimized, payload = read_run(replay / "rtl.log", replay / "rtl_output.csv")
        assert payload == reference, name
        assert all(original[key] == optimized[key] for key in unchanged_metrics), name
        shard_done = max(original["done0"], original["done1"])
        saved_cycles = original["cycles"] - optimized["cycles"]
        assert saved_cycles > 0, name
        cases[name] = dict(
            original_cycles=original["cycles"], optimized_cycles=optimized["cycles"],
            saved_cycles=saved_cycles, reduction_percent=100 * saved_cycles / original["cycles"],
            original_root_and_delivery_cycles=original["cycles"] - shard_done,
            optimized_root_and_delivery_cycles=optimized["cycles"] - shard_done,
            optimized_modeled_us_at_500_mhz=optimized["cycles"] / 500,
            bit_exact_q24_words=len(payload), optimized_rtl=optimized,
        )
        payloads[name] = payload
    assert payloads["operations"] == payloads["operations_stress"]
    assert cases["operations_stress"]["optimized_cycles"] > cases["operations"]["optimized_cycles"]
    total = cases["operations"]
    contiguous = json.loads((attention / "software_layout" / "results.json").read_text())
    contiguous_cycles = contiguous["contiguous"]["rtl"]["cycles"]
    central_us = original_results["baseline_us"]
    data = dict(
        scope="SmolLM2 layer-0 single-token attention after a 4096-token prompt",
        configuration="Two partitions, eight read credits, interleaved 4 KiB KV pages",
        timing="Verilator with Ramulator DDR4 completion replay including KV append; 500 MHz assumed",
        cases=cases,
        original_contiguous_cycles=contiguous_cycles,
        cumulative_reduction_percent=100 * (1 - total["optimized_cycles"] / contiguous_cycles),
        central_link_model_us=central_us,
        speedup_vs_central_link_model=central_us / total["optimized_modeled_us_at_500_mhz"],
    )
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Verified all {sum(case['bit_exact_q24_words'] for case in cases.values())} Q24 outputs.")


if __name__ == "__main__":
    main()
