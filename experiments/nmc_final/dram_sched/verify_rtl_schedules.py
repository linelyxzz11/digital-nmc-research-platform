"""Run real Ramulator + Verilator (reciprocal/kv_root.sv) bit-exact verification on top DRAM schedules."""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from sweep_sched import generate_trace, parse_stat

BURSTS = 12
WARM = (170, 171)
SHARED_INGRESS_CYCLES = 384
FIXTURES = ("q.hex", "kv0.hex", "kv1.hex", "append.hex", "reference.npy", "workload.json")


def dram_to_rtl_cycle(dram_completion, overlap_ingress=False):
    base = 0 if overlap_ingress else SHARED_INGRESS_CYCLES
    return base + (dram_completion * 5 + 7) // 8


def build_timing(trace_path, replies_path, status, overlap_ingress=False):
    by_address = {}
    slots = [0, 0]
    for row in trace_path.read_text().splitlines():
        shard, bank, addr = map(int, row.split())
        by_address[addr] = (shard, bank, slots[shard])
        slots[shard] += 1
    assert slots == [22536, 22524], slots
    deadlines = [np.zeros((2048 + s, BURSTS), dtype=np.int32) for s in (0, 1)]
    arrivals = []
    with replies_path.open() as f:
        for rec in csv.DictReader(f):
            address = int(rec["address"])
            shard, bank, index = by_address.pop(address)
            assert shard == int(rec["shard"]) and bank == int(rec["bank"])
            pos, burst = divmod(index, BURSTS)
            at = dram_to_rtl_cycle(int(rec["done_cycle"]) + 1, overlap_ingress=overlap_ingress)
            deadlines[shard][pos + WARM[shard], burst] = at
            arrivals.append(at)
    assert not by_address and len(arrivals) == 45060
    append_rtl = dram_to_rtl_cycle(status["append_done_cycle"], overlap_ingress=overlap_ingress)
    if overlap_ingress:
        # Shards start once Q + append arrive on the 8 B/cyc host link (cycle 384),
        # while DRAM cold prefetch started at cycle 0 and append writes issue causally at DRAM cycle 615.
        start_cycle = SHARED_INGRESS_CYCLES
        assert append_rtl >= SHARED_INGRESS_CYCLES
    else:
        start_cycle = append_rtl
        assert SHARED_INGRESS_CYCLES < append_rtl < min(arrivals)
    deadlines[1][-1, :] = append_rtl
    return deadlines, sorted(arrivals), start_cycle, append_rtl


def run_rtl_case(sim_bin, case_dir, fixture_dir, deadlines, arrivals, start_cycle,
                 ref_csv_path, stress=False):
    case_dir.mkdir(parents=True, exist_ok=True)
    for f in FIXTURES:
        dst = case_dir / f
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to((fixture_dir / f).resolve())
    for sid, times in enumerate(deadlines):
        np.savetxt(case_dir / f"ready{sid}.hex", times.ravel(), fmt="%08x")
    np.savetxt(case_dir / "arrivals.hex", arrivals, fmt="%08x")
    (case_dir / "config.hex").write_text(f"{start_cycle:08x}\n")

    cmd = [str(sim_bin), f"+CASE_DIR={case_dir}"]
    if stress:
        cmd.append("+STRESS")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "ATTENTION RTL PASS" in proc.stdout, proc.stdout
    (case_dir / "rtl.log").write_text(proc.stdout)
    mline = next(s for s in proc.stdout.splitlines() if s.startswith("METRICS "))
    metrics = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", mline)}

    with (case_dir / "rtl_output.csv").open() as f:
        rows = list(csv.DictReader(f))
    with ref_csv_path.open() as f:
        ref_rows = list(csv.DictReader(f))
    assert len(rows) == len(ref_rows) == 576
    vals = [int(r["value_q24"]) for r in rows]
    ref_vals = [int(r["value_q24"]) for r in ref_rows]
    assert vals == ref_vals, f"Bit-exact mismatch in {case_dir}!"
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--sim", type=Path, required=True)
    p.add_argument("--fixtures-root", type=Path, required=True)
    p.add_argument("--evidence-dir", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)

    schedules = [
        dict(
            id="baseline_page4k_w8",
            desc="Baseline: 2 shards, w=8, 4 KiB page-interleaved, serial append & ingress",
            layout="page4k_baseline", window=8, append_mode="serial_before",
            issue_mode="rr", append_bank=13, overlap_ingress=False,
        ),
        dict(
            id="opt1_page4k_bg_phase_w8",
            desc="Pure SW BG phase-offset: 2 shards, w=8, 4 KiB pages, Shard 1 banks (9,13,1,5)",
            layout="page4k_bg_phase", window=8, append_mode="serial_before",
            issue_mode="rr", append_bank=13, overlap_ingress=False,
        ),
        dict(
            id="opt2_staggered64B_w8",
            desc="Pure SW staggered 8 KiB open-row 64B BG-striping: 2 shards, w=8, rr",
            layout="staggered_row8k_64B", window=8, append_mode="serial_before",
            issue_mode="rr", append_bank=13, overlap_ingress=False,
        ),
        dict(
            id="opt3_staggered64B_w8_sharedpool",
            desc="Staggered 8 KiB open-row 64B BG-striping + shared 8-credit pool: 2 shards, w=8",
            layout="staggered_row8k_64B", window=8, append_mode="serial_before",
            issue_mode="shared_pool", append_bank=13, overlap_ingress=False,
        ),
        dict(
            id="opt4_staggered256B_w16",
            desc="Staggered 8 KiB open-row 256B BG-striping: 2 shards, w=16, rr",
            layout="staggered_row8k_256B", window=16, append_mode="serial_before",
            issue_mode="rr", append_bank=13, overlap_ingress=False,
        ),
        dict(
            id="opt5_prefetch_overlap_w8",
            desc="Staggered 64B + shared 8-credit pool + causal Q-ingress DRAM prefetch & Bank-15 append overlap",
            layout="staggered_row8k_64B", window=8, append_mode="overlap_at_614",
            issue_mode="shared_pool", append_bank=15, overlap_ingress=True,
        ),
    ]

    summary = []
    for cfg in schedules:
        sdir = args.work / cfg["id"]
        sdir.mkdir(parents=True, exist_ok=True)
        trace = sdir / "trace.txt"
        callbacks = sdir / "dram.csv"
        stats = sdir / "dram_stats.yaml"
        n_reads, _ = generate_trace(trace, 2, cfg["layout"], pair_bytes=768, warm_tokens=341)
        assert n_reads == 45060
        proc = subprocess.run([
            str(args.replay), str(args.config), str(trace), "2", str(cfg["window"]),
            str(callbacks), str(stats), cfg["append_mode"], cfg["issue_mode"],
            "12", str(cfg["append_bank"]),
        ], capture_output=True, text=True, check=True)
        status = json.loads(proc.stdout.splitlines()[-1])
        deadlines, arrivals, start_cycle, append_rtl = build_timing(
            trace, callbacks, status, overlap_ingress=cfg["overlap_ingress"]
        )
        cases_res = {}
        for cname, fname, stress in (
            ("operations", "operations", False),
            ("inventory", "inventory", True),
            ("operations_stress", "operations", True),
        ):
            metrics = run_rtl_case(
                args.sim, sdir / cname, args.fixtures_root / fname,
                deadlines, arrivals, start_cycle,
                args.evidence_dir / f"{cname}_outputs.csv", stress=stress,
            )
            cases_res[cname] = metrics

        row_hits = int(parse_stat(stats, "read_row_hits"))
        row_misses = int(parse_stat(stats, "read_row_misses"))
        row_conflicts = int(parse_stat(stats, "read_row_conflicts"))
        elapsed_dram = status["elapsed_cycles"]
        gbps = (45060 * 64) / (elapsed_dram * status["clock_ns"])
        ops_cyc = cases_res["operations"]["cycles"]
        inv_cyc = cases_res["inventory"]["cycles"]
        str_cyc = cases_res["operations_stress"]["cycles"]

        rec = dict(
            **cfg,
            dram=dict(
                elapsed_cycles=elapsed_dram,
                last_read_cycle=status["last_read_cycle"],
                append_done_cycle=status["append_done_cycle"],
                shard_last_cycles=status["shard_last_cycles"],
                shard_tail_cycles=max(status["shard_last_cycles"]) - min(status["shard_last_cycles"]),
                drain_us=elapsed_dram * status["clock_ns"] / 1000.0,
                effective_GBps=gbps,
                read_row_hits=row_hits,
                read_row_misses=row_misses,
                read_row_conflicts=row_conflicts,
                peak_outstanding=status["peak_outstanding"],
            ),
            start_rtl_cycle=start_cycle,
            append_done_rtl_cycle=append_rtl,
            last_cold_read_cycle=max(arrivals),
            bit_exact_all_3_cases=True,
            cases=cases_res,
            operations_us_at_500_mhz=ops_cyc / 500.0,
            speedup_vs_central_722us=722.016 / (ops_cyc / 500.0),
        )
        summary.append(rec)
        print(f"{cfg['id']:<32} DRAM={elapsed_dram:>6} ({gbps:6.3f} GB/s) "
              f"last_cold={max(arrivals):>6} done1={cases_res['operations']['done1']:>6} "
              f"ops={ops_cyc:>6} inv={inv_cyc:>6} staged={cases_res['operations']['max_staged_bytes']:>6} PASS(576/576)")

    args.out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
