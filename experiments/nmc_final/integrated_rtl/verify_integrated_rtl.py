#!/usr/bin/env python3
"""End-to-end Verilator verification of Phase 3 Stacked Integrated RTL:
1. Stacked Lossless FP16: dram-sched (opt2_staggered64B_w8, opt5_prefetch_overlap_w8)
   + rtl-opt (opt kv_shard.sv + 616-cyc opt kv_root.sv)
2. Stacked INT8 KV: dram-sched (int8_sym_tok_w8_staggered64B_overlap,
   int8_sym_tok_w16_staggered256B_overlap) + baseline kv-quant w8/w16 traces
   + 3-stage pipelined kv_shard_int8_opt.sv + 616-cyc opt kv_root.sv
"""
import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
BASE_DIR = WORKSPACE / "baselines/kv_attention_rtl"
OPT_DIR = WORKSPACE / "rtl_opt"
INT_DIR = WORKSPACE / "integrated_rtl"
DRAM_Q_DIR = WORKSPACE / "dram_sched" / "quant_traces"
DRAM_FP16_VERIFIED = Path("/tmp/nmc_dram_sched/rtl_verified")
KVQ_INT8_W8 = Path("/tmp/nmc_kv_quant/rtl_int8")
KVQ_INT8_W16 = Path("/tmp/nmc_kv_quant/rtl_int8_w16")

CENTRAL_FP16_US = 722.016
CENTRAL_INT8_US = 341.056  # Fair INT8 centralized 4 GB/s link baseline (from kv-quant #13)


def run(cmd):
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("FAILED:", " ".join(map(str, cmd)), file=sys.stderr)
        print(res.stdout, file=sys.stderr)
        print(res.stderr, file=sys.stderr)
        sys.exit(res.returncode)
    return res.stdout


def parse_metrics(log_text, pass_marker):
    assert pass_marker in log_text, log_text
    line = next(l for l in log_text.splitlines() if l.startswith("METRICS "))
    return {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}


def verify_q24(out_csv, ref_csv, metrics):
    with out_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    with ref_csv.open(newline="") as f:
        ref_rows = list(csv.DictReader(f))
    assert len(rows) == 576 and len(ref_rows) == 576
    assert [(int(r["head"]), int(r["lane"])) for r in rows] == [
        (h, l) for h in range(9) for l in range(64)
    ]
    cycles = [int(r["cycle"]) for r in rows]
    assert cycles == sorted(set(cycles))
    assert cycles[0] == metrics["first_output"]
    assert cycles[-1] == metrics["last_output"] == metrics["cycles"] - 1
    got = [int(r["value_q24"]) for r in rows]
    ref = [int(r["value_q24"]) for r in ref_rows]
    assert got == ref, f"Q24 mismatch: {out_csv} vs {ref_csv}"
    return got


def build_int8_timing_from_dram_sched(trace_dir, overlap_ingress=True, start_rtl=344):
    """Map dram-sched INT8 staggered Ramulator callbacks onto per-token 6-beat deadlines."""
    warm = (330, 331)
    trace_path = trace_dir / "trace.txt"
    csv_path = trace_dir / "dram.csv"
    dram_json = json.loads((trace_dir / "dram.json").read_text())

    by_addr = {}
    slots = [0, 0]
    for row in trace_path.read_text().splitlines():
        shard, bank, addr = map(int, row.split())
        by_addr[addr] = (shard, bank, slots[shard])
        slots[shard] += 1
    assert slots == [10631, 10624], slots

    def to_500mhz(dram_cyc):
        base = 0 if overlap_ingress else start_rtl
        return base + (dram_cyc * 5 + 7) // 8

    shard_times = [[0] * slots[0], [0] * slots[1]]
    arrivals = []
    with csv_path.open() as f:
        for rec in csv.DictReader(f):
            addr = int(rec["address"])
            shard, bank, idx = by_addr.pop(addr)
            assert shard == int(rec["shard"]) and bank == int(rec["bank"])
            at = to_500mhz(int(rec["done_cycle"]) + 1)
            shard_times[shard][idx] = at
            arrivals.append(at)
    assert not by_addr and len(arrivals) == 21255

    # Every 16 cold tokens = 99 bursts (3 scale bursts + 96 data bursts).
    deadlines = [[[0] * 6 for _ in range(2048 + s)] for s in (0, 1)]
    for s in (0, 1):
        cold_toks = 2048 - warm[s]
        times = shard_times[s]
        for t in range(cold_toks):
            blk = t // 16
            in_blk = t % 16
            rem_toks = min(16, cold_toks - blk * 16)
            scale_bursts = (rem_toks * 12 + 63) // 64
            base = blk * 99
            scale_ready = max(times[base:base + scale_bursts])
            data_base = base + scale_bursts + in_blk * 6
            for b in range(6):
                deadlines[s][warm[s] + t][b] = max(scale_ready, times[data_base + b])

    append_rtl = to_500mhz(dram_json["append_done_cycle"])
    deadlines[1][-1] = [append_rtl] * 6
    return deadlines, sorted(arrivals), start_rtl, append_rtl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workdir", type=Path, default=Path("/tmp/nmc_integrated_rtl"))
    p.add_argument("--out-dir", type=Path, default=INT_DIR)
    args = p.parse_args()

    work = args.workdir
    logs_dir = args.out_dir / "logs"
    work.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Generate exp_constants.svh and tb_full.sv
    (work / "exp_constants.svh").write_text(run([sys.executable, str(BASE_DIR / "make_exp.py")]))
    tb_full = work / "tb_full.sv"
    run([sys.executable, str(BASE_DIR / "fpga" / "full_replay_tb.py"),
         str(BASE_DIR / "tb.sv"), str(tb_full)])

    # -------------------------------------------------------------------------
    # 1. Build & Verify Stacked Lossless FP16 (dram-sched + opt shard + opt root)
    # -------------------------------------------------------------------------
    fp16_sim = work / "fp16_sim"
    run([
        "verilator", "--binary", "--timing", "--unroll-count", "128", "-j", "6", f"-I{work}",
        "--top-module", "tb",
        "--Mdir", str(work / "fp16_build"), "-o", str(fp16_sim),
        str(BASE_DIR / "kv_math.sv"), str(OPT_DIR / "kv_shard.sv"),
        str(OPT_DIR / "kv_root.sv"), str(OPT_DIR / "kv_attention_stream.sv"),
        str(tb_full),
    ])

    fp16_results = {}
    for sched in ("opt2_staggered64B_w8", "opt5_prefetch_overlap_w8"):
        cases = {}
        for cname, stress in (("operations", False), ("inventory", True), ("operations_stress", True)):
            dst = work / f"fp16_{sched}_{cname}"
            dst.mkdir(parents=True, exist_ok=True)
            src = DRAM_FP16_VERIFIED / sched / cname
            for f in ("append.hex", "arrivals.hex", "config.hex", "kv0.hex", "kv1.hex",
                      "q.hex", "ready0.hex", "ready1.hex", "reference.npy", "workload.json"):
                link = dst / f
                if link.exists() or link.is_symlink():
                    link.unlink()
                link.symlink_to((src / f).resolve())
            cmd = [str(fp16_sim), f"+CASE_DIR={dst}"] + (["+STRESS"] if stress else [])
            log_text = run(cmd)
            (logs_dir / f"fp16_{sched}_{cname}.log").write_text(log_text)
            m = parse_metrics(log_text, "ATTENTION RTL PASS")
            verify_q24(dst / "rtl_output.csv", BASE_DIR / "evidence" / f"{cname}_outputs.csv", m)
            shard_done = max(m["done0"], m["done1"])
            us = m["cycles"] / 500.0
            cases[cname] = dict(
                cycles=m["cycles"],
                modeled_us_at_500_mhz=us,
                root_and_delivery_cycles=m["cycles"] - shard_done,
                speedup_vs_fp16_central=CENTRAL_FP16_US / us,
                speedup_vs_fp16_nmc_baseline=127011 / m["cycles"],
                cumulative_reduction_vs_contiguous_pct=100.0 * (1.0 - m["cycles"] / 198411),
                bit_exact_q24_words=576,
                total_staged_bytes_including_pingpong=m["max_staged_bytes"] + 1536,
                rtl_metrics=m,
            )
        fp16_results[sched] = cases

    # -------------------------------------------------------------------------
    # 2. Build & Verify Stacked INT8 KV (3-stage kv_shard_int8_opt + opt kv_root)
    # -------------------------------------------------------------------------
    int8_sim = work / "int8_sim"
    run([
        "verilator", "--binary", "--timing", "--unroll-count", "128", "-j", "6", f"-I{work}",
        "--top-module", "tb_int8_opt",
        "--Mdir", str(work / "int8_build"), "-o", str(int8_sim),
        str(BASE_DIR / "kv_math.sv"), str(INT_DIR / "kv_shard_int8_opt.sv"),
        str(OPT_DIR / "kv_root.sv"), str(INT_DIR / "tb_int8_opt.sv"),
    ])

    int8_results = {}

    # 2a. On kv-quant's baseline page4k w8 trace (for apples-to-apples RTL-only gain on INT8)
    page4k_cases = {}
    for cname, stress in (("operations", False), ("inventory", True), ("operations_stress", True)):
        dst = work / f"int8_page4k_w8_{cname}"
        dst.mkdir(parents=True, exist_ok=True)
        src = KVQ_INT8_W8 / cname
        for f in ("q.hex", "kv0.hex", "kv1.hex", "scl0.hex", "scl1.hex",
                  "append.hex", "ready0.hex", "ready1.hex", "arrivals.hex", "config.hex"):
            link = dst / f
            if link.exists() or link.is_symlink():
                link.unlink()
            link.symlink_to((src / f).resolve())
        cmd = [str(int8_sim), f"+CASE_DIR={dst}"] + (["+STRESS"] if stress else [])
        log_text = run(cmd)
        (logs_dir / f"int8_page4k_w8_{cname}.log").write_text(log_text)
        m = parse_metrics(log_text, "ATTENTION INT8 RTL PASS")
        verify_q24(dst / "rtl_output.csv", src / "rtl_output.csv", m)
        shard_done = max(m["done0"], m["done1"])
        us = m["cycles"] / 500.0
        page4k_cases[cname] = dict(
            cycles=m["cycles"],
            modeled_us_at_500_mhz=us,
            root_and_delivery_cycles=m["cycles"] - shard_done,
            speedup_vs_fp16_nmc_baseline=127011 / m["cycles"],
            speedup_vs_fp16_central=CENTRAL_FP16_US / us,
            fair_speedup_vs_int8_central=CENTRAL_INT8_US / us,
            bit_exact_vs_kv_quant_int8=576,
            rtl_metrics=m,
        )
    int8_results["page4k_w8_kvquant_trace"] = page4k_cases

    # 2b. On dram-sched's staggered + causal prefetch + Bank-15 append INT8 traces (w8 & w16)
    for sched in ("int8_sym_tok_w8_staggered64B_overlap", "int8_sym_tok_w16_staggered256B_overlap"):
        deadlines, arrivals, start_rtl, append_rtl = build_int8_timing_from_dram_sched(
            DRAM_Q_DIR / sched, overlap_ingress=True, start_rtl=344
        )
        cases = {}
        for cname, stress in (("operations", False), ("inventory", True), ("operations_stress", True)):
            dst = work / f"int8_{sched}_{cname}"
            dst.mkdir(parents=True, exist_ok=True)
            src_data = KVQ_INT8_W8 / cname
            for f in ("q.hex", "kv0.hex", "kv1.hex", "scl0.hex", "scl1.hex", "append.hex"):
                link = dst / f
                if link.exists() or link.is_symlink():
                    link.unlink()
                link.symlink_to((src_data / f).resolve())
            (dst / "ready0.hex").write_text("\n".join(f"{v:08x}" for row in deadlines[0] for v in row) + "\n")
            (dst / "ready1.hex").write_text("\n".join(f"{v:08x}" for row in deadlines[1] for v in row) + "\n")
            (dst / "arrivals.hex").write_text("\n".join(f"{v:08x}" for v in arrivals) + "\n")
            (dst / "config.hex").write_text(f"{start_rtl:08x}\n")

            cmd = [str(int8_sim), f"+CASE_DIR={dst}"] + (["+STRESS"] if stress else [])
            log_text = run(cmd)
            (logs_dir / f"int8_{sched}_{cname}.log").write_text(log_text)
            m = parse_metrics(log_text, "ATTENTION INT8 RTL PASS")
            verify_q24(dst / "rtl_output.csv", src_data / "rtl_output.csv", m)
            shard_done = max(m["done0"], m["done1"])
            us = m["cycles"] / 500.0
            cases[cname] = dict(
                cycles=m["cycles"],
                modeled_us_at_500_mhz=us,
                root_and_delivery_cycles=m["cycles"] - shard_done,
                start_rtl_cycle=start_rtl,
                append_done_rtl_cycle=append_rtl,
                speedup_vs_fp16_nmc_baseline=127011 / m["cycles"],
                speedup_vs_fp16_central=CENTRAL_FP16_US / us,
                fair_speedup_vs_int8_central=CENTRAL_INT8_US / us,
                bit_exact_vs_kv_quant_int8=576,
                rtl_metrics=m,
            )
        int8_results[sched] = cases

    summary = dict(
        scope="Phase 3 Stacked Integrated NMC Attention RTL (dram-sched + kv-quant + rtl-opt)",
        clock_mhz=500,
        central_fp16_us=CENTRAL_FP16_US,
        central_int8_us=CENTRAL_INT8_US,
        fp16_shared_reciprocal_baseline_cycles=127011,
        stacked_lossless_fp16=fp16_results,
        stacked_int8_kv=int8_results,
    )
    out_json = args.out_dir / "results.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"ALL PHASE 3 STACKED INTEGRATIONS PASSED! Saved {out_json}")
    fp16_best = fp16_results["opt5_prefetch_overlap_w8"]["operations"]
    int8_w8 = int8_results["int8_sym_tok_w8_staggered64B_overlap"]["operations"]
    int8_w16 = int8_results["int8_sym_tok_w16_staggered256B_overlap"]["operations"]
    print(f"  Stacked FP16 (opt5+optShard+optRoot):  {fp16_best['cycles']} cyc ({fp16_best['modeled_us_at_500_mhz']:.3f} us, {fp16_best['speedup_vs_fp16_central']:.3f}x vs FP16 central)")
    print(f"  Stacked INT8 (w8 staggered+overlap):   {int8_w8['cycles']} cyc ({int8_w8['modeled_us_at_500_mhz']:.3f} us, {int8_w8['speedup_vs_fp16_nmc_baseline']:.3f}x vs FP16 NMC, {int8_w8['fair_speedup_vs_int8_central']:.3f}x fair vs INT8 central)")
    print(f"  Stacked INT8 (w16 staggered+overlap):  {int8_w16['cycles']} cyc ({int8_w16['modeled_us_at_500_mhz']:.3f} us, {int8_w16['speedup_vs_fp16_nmc_baseline']:.3f}x vs FP16 NMC, {int8_w16['fair_speedup_vs_int8_central']:.3f}x fair vs INT8 central)")


if __name__ == "__main__":
    main()
