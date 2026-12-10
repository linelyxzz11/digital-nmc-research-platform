#!/usr/bin/env python3
"""End-to-end Verilator build, bit-exact verification, and scaling benchmark
for the optimized NMC attention RTL (kv_root.sv + kv_shard.sv).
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
FIXTURE_ROOT = Path("/private/tmp/nmc-kv-attn-rtl.afASMY")


def run(cmd, **kwargs):
    res = subprocess.run(cmd, capture_output=True, text=True, **kwargs)
    if res.returncode != 0:
        print("FAILED:", " ".join(map(str, cmd)), file=sys.stderr)
        print(res.stdout, file=sys.stderr)
        print(res.stderr, file=sys.stderr)
        sys.exit(res.returncode)
    return res.stdout


def parse_metrics(log_text):
    assert "ATTENTION RTL PASS" in log_text, log_text
    line = next(l for l in log_text.splitlines() if l.startswith("METRICS "))
    return {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}


def verify_case_outputs(out_csv, ref_csv, metrics):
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
    assert got == ref, f"Q24 mismatch between {out_csv} and {ref_csv}"
    return got


def link_fixtures(dst_dir, case_name):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "append.hex", "arrivals.hex", "config.hex", "kv0.hex", "kv1.hex",
        "q.hex", "ready0.hex", "ready1.hex", "reference.npy", "workload.json",
    ):
        link = dst_dir / fname
        target = FIXTURE_ROOT / case_name / fname
        assert target.exists(), f"Missing fixture {target}"
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=Path("/tmp/nmc_rtl_opt"))
    parser.add_argument("--out-dir", type=Path, default=OPT_DIR)
    args = parser.parse_args()

    work = args.workdir
    logs_dir = args.out_dir / "logs"
    work.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate exp_constants.svh & tb_full.sv
    exp_svh = work / "exp_constants.svh"
    exp_svh.write_text(run([sys.executable, str(BASE_DIR / "make_exp.py")]))
    tb_full = work / "tb_full.sv"
    run([sys.executable, str(BASE_DIR / "fpga" / "full_replay_tb.py"),
         str(BASE_DIR / "tb.sv"), str(tb_full)])

    # 2. Directed reciprocal unit test
    run([
        "verilator", "--binary", "--timing", "-j", "6", f"-I{work}",
        "--top-module", "tb_reciprocal",
        "--Mdir", str(work / "unit_build"), "-o", str(work / "unit_sim"),
        str(BASE_DIR / "kv_math.sv"), str(OPT_DIR / "kv_root.sv"),
        str(OPT_DIR / "tb_reciprocal.sv"),
    ])
    directed_log = run([str(work / "unit_sim")])
    (logs_dir / "directed.log").write_text(directed_log)
    m = re.search(r"DIRECTED PASS: (\d+) words, (\d+) exact quotient corrections, (\d+) cycles", directed_log)
    assert m, directed_log
    directed_info = dict(words=int(m.group(1)), corrections=int(m.group(2)), cycles=int(m.group(3)))

    # 3. 2-frame stream protocol tests (root-only and combined)
    stream_info = {}
    for tag, shard_sv in [("root_only", BASE_DIR / "kv_shard.sv"), ("combined", OPT_DIR / "kv_shard.sv")]:
        run([
            "verilator", "--binary", "--timing", "--unroll-count", "128", "-j", "6", f"-I{work}",
            "--top-module", "tb_stream",
            "--Mdir", str(work / f"stream_{tag}_build"), "-o", str(work / f"stream_{tag}_sim"),
            str(BASE_DIR / "kv_math.sv"), str(shard_sv),
            str(OPT_DIR / "kv_root.sv"), str(OPT_DIR / "kv_attention_stream.sv"),
            str(BASE_DIR / "fpga" / "tb_stream.sv"),
        ])
        slog = run([str(work / f"stream_{tag}_sim")])
        (logs_dir / f"stream_{tag}.log").write_text(slog)
        frames = [int(x) for x in re.findall(r"frame passed: 576 output words, (\d+) cycles", slog)]
        assert len(frames) == 2, slog
        stream_info[tag] = dict(frames_passed=2, frame_cycles=frames)

    # 4. Full 4K SmolLM2 replays: root-only & combined
    recip_baseline = json.loads((BASE_DIR / "reciprocal" / "results.json").read_text())
    orig_contiguous = recip_baseline["original_contiguous_cycles"]
    central_us = recip_baseline["central_link_model_us"]

    replay_configs = {}
    for tag, shard_sv in [("root_only", BASE_DIR / "kv_shard.sv"), ("combined", OPT_DIR / "kv_shard.sv")]:
        sim_bin = work / f"replay_{tag}_sim"
        run([
            "verilator", "--binary", "--timing", "--unroll-count", "128", "-j", "6", f"-I{work}",
            "--top-module", "tb",
            "--Mdir", str(work / f"replay_{tag}_build"), "-o", str(sim_bin),
            str(BASE_DIR / "kv_math.sv"), str(shard_sv),
            str(OPT_DIR / "kv_root.sv"), str(OPT_DIR / "kv_attention_stream.sv"),
            str(tb_full),
        ])
        cases = {}
        payloads = {}
        for cname, stress in [("operations", False), ("inventory", True), ("operations_stress", True)]:
            cdir = work / f"{tag}_{cname}"
            link_fixtures(cdir, cname)
            cmd = [str(sim_bin), f"+CASE_DIR={cdir}"] + (["+STRESS"] if stress else [])
            rlog = run(cmd)
            (logs_dir / f"{tag}_{cname}.log").write_text(rlog)
            metrics = parse_metrics(rlog)
            ref_csv = BASE_DIR / "evidence" / f"{cname}_outputs.csv"
            payload = verify_case_outputs(cdir / "rtl_output.csv", ref_csv, metrics)
            payloads[cname] = payload

            base_case = recip_baseline["cases"][cname]
            base_cycles = base_case["optimized_cycles"]
            orig_cycles = base_case["original_cycles"]
            shard_done = max(metrics["done0"], metrics["done1"])
            root_cyc = metrics["cycles"] - shard_done
            cases[cname] = dict(
                original_divider_cycles=orig_cycles,
                shared_reciprocal_baseline_cycles=base_cycles,
                optimized_cycles=metrics["cycles"],
                saved_vs_shared_reciprocal=base_cycles - metrics["cycles"],
                reduction_vs_shared_reciprocal_pct=100.0 * (base_cycles - metrics["cycles"]) / base_cycles,
                baseline_root_and_delivery_cycles=base_case["optimized_root_and_delivery_cycles"],
                optimized_root_and_delivery_cycles=root_cyc,
                root_speedup_vs_shared_reciprocal=base_case["optimized_root_and_delivery_cycles"] / root_cyc,
                modeled_us_at_500_mhz=metrics["cycles"] / 500.0,
                speedup_vs_central_link_model=central_us / (metrics["cycles"] / 500.0),
                cumulative_reduction_vs_contiguous_pct=100.0 * (1.0 - metrics["cycles"] / orig_contiguous),
                bit_exact_q24_words=len(payload),
                rtl_metrics=metrics,
                total_staged_bytes_including_pingpong=(
                    metrics["max_staged_bytes"] + (1536 if tag == "combined" else 0)
                ),
            )
            if tag == "root_only":
                for k in ("done0", "done1", "max_staged_bytes", "compute0", "compute1", "wait0", "wait1"):
                    assert metrics[k] == base_case["optimized_rtl"][k], f"root_only mismatch on {k}"
        assert payloads["operations"] == payloads["operations_stress"]
        replay_configs[tag] = cases

    # 5. Shard KV delivery scaling sweep (optimized vs baseline)
    scaling_rows = []
    scaling_log_lines = []
    for bpt in (12, 6, 3):
        run([
            "verilator", "--binary", "--timing", "--unroll-count", "128", "-j", "6", f"-I{work}",
            "--top-module", "tb_shard_scaling",
            "-GTOKENS=2049", f"-GBEATS_PER_TOKEN={bpt}",
            "--Mdir", str(work / f"scale_opt_b{bpt}_build"),
            "-o", str(work / f"scale_opt_b{bpt}_sim"),
            str(BASE_DIR / "kv_math.sv"), str(OPT_DIR / "kv_shard.sv"),
            str(OPT_DIR / "tb_shard_scaling.sv"),
        ])

    sweep_points = [
        ("FP16_1x_DRAM", 12, 119239, 119252),
        ("FP16_2x_DRAM", 12, 59620, 61470),
        ("FP16_4x_DRAM", 12, 29810, 61470),
        ("FP16_Peak_ZeroWait", 12, 0, 61470),
        ("INT8_1x_DRAM_6beat", 6, 54544, 54556),
        ("INT8_2x_DRAM_6beat", 6, 27272, 49176),
        ("INT8_Peak_ZeroWait", 6, 0, 49176),
        ("INT4_1x_DRAM_3beat", 3, 22081, 43029),
        ("INT4_Peak_ZeroWait", 3, 0, 43029),
    ]
    for label, bpt, dram_cyc, base_shard_cyc in sweep_points:
        out = run([str(work / f"scale_opt_b{bpt}_sim"), f"+DRAM_CYC={dram_cyc}"])
        line = next(l for l in out.splitlines() if l.startswith("SCALING "))
        scaling_log_lines.append(f"{label}: {line}")
        vals = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
        scaling_rows.append(dict(
            scenario=label,
            beats_per_token=bpt,
            dram_cycles=dram_cyc,
            baseline_shard_cycles=base_shard_cyc,
            optimized_shard_cycles=vals["total_cyc"],
            optimized_compute_cycles=vals["compute_cyc"],
            optimized_wait_cycles=vals["wait_cyc"],
            shard_speedup=round(base_shard_cyc / vals["total_cyc"], 3),
        ))
    (logs_dir / "shard_scaling.log").write_text("\n".join(scaling_log_lines) + "\n")

    results = dict(
        scope="SmolLM2-135M layer-0 single-token attention after 4,096-token prompt (4,097 positions)",
        configuration="Two partitions, eight read credits, interleaved 4 KiB KV pages, 500 MHz assumed",
        baseline_reference="NMC_kv_attention_rtl_20261207/reciprocal/results.json",
        central_link_model_us=central_us,
        original_contiguous_cycles=orig_contiguous,
        directed_unit_test=directed_info,
        stream_protocol_tests=stream_info,
        root_only_optimization=replay_configs["root_only"],
        combined_root_and_shard_optimization=replay_configs["combined"],
        shard_delivery_scaling=scaling_rows,
    )
    out_json = args.out_dir / "results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"ALL VERIFICATIONS PASSED! Saved {out_json}")
    print(f"  Root-only ops:  {replay_configs['root_only']['operations']['optimized_cycles']} cyc "
          f"(Root: {replay_configs['root_only']['operations']['optimized_root_and_delivery_cycles']} cyc)")
    print(f"  Combined ops:   {replay_configs['combined']['operations']['optimized_cycles']} cyc "
          f"(Root: {replay_configs['combined']['operations']['optimized_root_and_delivery_cycles']} cyc, "
          f"max_staged: {replay_configs['combined']['operations']['total_staged_bytes_including_pingpong']} B)")


if __name__ == "__main__":
    main()
