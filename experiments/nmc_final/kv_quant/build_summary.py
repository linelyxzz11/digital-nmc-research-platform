"""Consolidate accuracy, multi-step PPL, Ramulator replays, and Verilator RTL logs into results.json."""
import csv
import json
import re
from pathlib import Path
import numpy as np

KV_DIR = Path(__file__).resolve().parents[1] / "kv_quant"


def parse_rtl_case(case_dir: Path):
    log = (case_dir / "rtl.log").read_text()
    m = re.search(
        r"METRICS cycles=(\d+) done0=(\d+) done1=(\d+) first_output=(\d+) last_output=(\d+) "
        r"max_staged_bytes=(\d+) compute0=(\d+) compute1=(\d+) wait0=(\d+) wait1=(\d+)",
        log,
    )
    assert m, f"Missing METRICS in {case_dir / 'rtl.log'}"
    keys = ("cycles", "done0", "done1", "first_output", "last_output",
            "max_staged_bytes", "compute0", "compute1", "wait0", "wait1")
    metrics = {k: int(v) for k, v in zip(keys, m.groups())}

    ref = np.load(case_dir / "reference.npy")
    qref = np.load(case_dir / "quant_reference.npy")
    out = np.zeros((9, 64), dtype=np.float64)
    q24 = np.zeros((9, 64), dtype=np.int64)
    with (case_dir / "rtl_output.csv").open() as f:
        for row in csv.DictReader(f):
            h, l, v = int(row["head"]), int(row["lane"]), int(row["value_q24"])
            q24[h, l] = v
            out[h, l] = v / float(2**24)
    diff_fp64 = out - ref
    diff_qref = out - qref
    metrics["modeled_us_at_500_mhz"] = round(metrics["cycles"] / 500.0, 3)
    metrics["vs_fp64_max_abs"] = float(np.max(np.abs(diff_fp64)))
    metrics["vs_fp64_rel_l2"] = float(np.linalg.norm(diff_fp64) / np.linalg.norm(ref))
    metrics["vs_int8_sw_max_abs"] = float(np.max(np.abs(diff_qref)))
    metrics["vs_int8_sw_rel_l2"] = float(np.linalg.norm(diff_qref) / np.linalg.norm(qref))
    return metrics, q24


def main():
    acc = json.loads((KV_DIR / "accuracy_sweep.json").read_text())
    ppl = json.loads((KV_DIR / "multistep_ppl.json").read_text())
    ram = json.loads((KV_DIR / "ramulator_quant.json").read_text())

    # Index accuracy and ppl by (family, scheme, sink)
    acc_idx = {(r["family"], r["scheme"], r["sink_fp16"]): r
               for fam in acc["families"].values() for r in fam["records"]}
    ppl_idx = {(r["family"], r["scheme"], r["sink_fp16"]): r
               for fam in ppl["families"].values() for r in fam}
    ram_idx = {r["name"]: r for r in ram}

    # Parse Verilator INT8 RTL runs
    w8_ops, w8_ops_q24 = parse_rtl_case(Path("/tmp/nmc_kv_quant/rtl_int8/operations"))
    w8_inv, _ = parse_rtl_case(Path("/tmp/nmc_kv_quant/rtl_int8/inventory"))
    w8_str, w8_str_q24 = parse_rtl_case(Path("/tmp/nmc_kv_quant/rtl_int8/operations_stress"))
    w16_ops, _ = parse_rtl_case(Path("/tmp/nmc_kv_quant/rtl_int8_w16/operations"))
    w16_inv, _ = parse_rtl_case(Path("/tmp/nmc_kv_quant/rtl_int8_w16/inventory"))

    rtl_verified = dict(
        module="kv_shard_int8.sv + NMC_kv_attention_rtl_20261207/reciprocal/kv_root.sv",
        scheme="int8_sym_tok (396 B/tok: 384 B data + 12 B FP16 scales, 661 warm / 3,435 cold, 21,255 Ramulator bursts)",
        baseline_fp16_nmc_cycles=127011,
        baseline_fp16_nmc_us=254.022,
        baseline_fp16_central_us=722.016,
        quant_int8_central_us=ram_idx["int8_sym_tok_2s_w8"]["central_quant_us"],
        w8=dict(
            operations=w8_ops,
            inventory_stress=w8_inv,
            operations_stress=w8_str,
            same_input_stress_bit_exact_q24_words=int(np.sum(w8_ops_q24 == w8_str_q24)),
            speedup_vs_fp16_nmc=round(254.022 / w8_ops["modeled_us_at_500_mhz"], 3),
            speedup_vs_fp16_central=round(722.016 / w8_ops["modeled_us_at_500_mhz"], 3),
            fair_speedup_vs_int8_central=round(ram_idx["int8_sym_tok_2s_w8"]["central_quant_us"] / w8_ops["modeled_us_at_500_mhz"], 3),
        ),
        w16=dict(
            operations=w16_ops,
            inventory_stress=w16_inv,
            speedup_vs_fp16_nmc=round(254.022 / w16_ops["modeled_us_at_500_mhz"], 3),
            speedup_vs_fp16_central=round(722.016 / w16_ops["modeled_us_at_500_mhz"], 3),
            fair_speedup_vs_int8_central=round(ram_idx["int8_sym_tok_2s_w16"]["central_quant_us"] / w16_ops["modeled_us_at_500_mhz"], 3),
        ),
    )

    # Build clean Pareto summary table across key schemes
    pareto_specs = [
        ("FP16 Baseline (2s/w8)",          "fp16",                   0, "fp16_baseline"),
        ("INT8 Sym FP16-scale (2s/w8)",    "int8_sym_tok",           0, "int8_sym_tok_2s_w8"),
        ("INT8 Sym FP16-scale (2s/w16)",   "int8_sym_tok",           0, "int8_sym_tok_2s_w16"),
        ("INT8 Sym E8M0-shift (2s/w8)",    "int8_po2_tok",           0, "int8_po2_tok_2s_w8"),
        ("INT8 Sym E8M0-shift (2s/w16)",   "int8_po2_tok",           0, "int8_po2_tok_2s_w16"),
        ("Mixed K8sym/V4asym-g32+s4 (w8)", "k8sym_v4asym_g32",       4, "k8v4_g32_s4_2s_w8"),
        ("Mixed K8sym/V4asym-g32+s4 (w16)","k8sym_v4asym_g32",       4, "k8v4_g32_s4_2s_w16"),
        ("INT4 Per-Tok g32+s4 (w8)",       "k4asym_g32_v4asym_g32",  4, "k4v4_g32_s4_2s_w8"),
        ("KIVI INT4 Ch64-K/g32-V+s4 (w8)", "k4asym_ch64_v4asym_g32", 4, "kivi4_ch64_s4_2s_w8"),
        ("KIVI INT4 Ch64-K/g32-V+s4 (w16)","k4asym_ch64_v4asym_g32", 4, "kivi4_ch64_s4_2s_w16"),
    ]
    pareto = []
    for label, scheme, sink, rname in pareto_specs:
        ao = acc_idx[("operations", scheme, sink)]
        ai = acc_idx[("inventory", scheme, sink)]
        po = ppl_idx.get(("operations", scheme, sink), {})
        pi = ppl_idx.get(("inventory", scheme, sink), {})
        rm = ram_idx[rname]
        # Also compute 2x-lane shard (18,441 compute cycles) + opt root (1,000 cycles) for compute-bound INT4
        shard_2x_done = max(rm["last_cold_read_500mhz_cycles"] + 20, rm["ingress_500mhz_cycles"] + 18441)
        us_2x_opt_root = round((shard_2x_done + 1000) / 500.0, 3)
        pareto.append(dict(
            label=label,
            scheme=scheme,
            sink_fp16=sink,
            bytes_per_token=rm["bytes_per_token"],
            warm_tokens_per_layer=rm["warm_tokens"],
            cold_bursts_per_layer=rm["total_bursts"],
            dram_drain_us=rm["dram_drain_us"],
            effective_read_GBps=rm["effective_read_GBps"],
            last_cold_500mhz_cycles=rm["last_cold_read_500mhz_cycles"],
            shard_compute_cycles_64lane=rm["shard_compute_cycles"],
            bottleneck_64lane="COMPUTE" if rm["compute_bound_pingpong"] else "DRAM",
            nmc_us_cur_root=rm["modeled_total_us_cur_root"],
            nmc_us_opt_root=rm["modeled_total_us_opt_root"],
            nmc_us_2xlane_opt_root=us_2x_opt_root,
            central_quant_us=rm["central_quant_us"],
            speedup_vs_fp16_nmc_cur_root=rm["speedup_vs_fp16_nmc_cur_root"],
            speedup_vs_fp16_central_cur_root=rm["speedup_vs_fp16_central_cur_root"],
            fair_speedup_vs_quant_central_cur_root=rm["fair_speedup_vs_quant_central_cur_root"],
            fair_speedup_vs_quant_central_2xlane_opt_root=round(rm["central_quant_us"] / us_2x_opt_root, 3),
            ops_l0_max_abs=ao["layer0_max_abs_err"],
            ops_l0_rel_l2=ao["layer0_rel_l2_err"],
            ops_30L_kl=ao["kl_divergence"],
            inv_30L_kl=ai["kl_divergence"],
            top1_both_match=bool(ao["top1_match"] and ai["top1_match"]),
            ops_ppl64_delta_pct=po.get("delta_ppl_pct"),
            inv_ppl64_delta_pct=pi.get("delta_ppl_pct"),
            ops_gen16_match=po.get("gen_exact_matches"),
            inv_gen16_match=pi.get("gen_exact_matches"),
        ))

    summary = dict(
        scope="In-memory KV quantization for SmolLM2-135M-Instruct (4K context, 30 layers, 7.5 MiB warm SRAM, DDR4-1600K x64)",
        model="HuggingFaceTB/SmolLM2-135M-Instruct",
        revision=acc["revision"],
        pareto_frontier=pareto,
        verilator_rtl_int8=rtl_verified,
        artifacts=dict(
            accuracy_sweep="accuracy_sweep.json",
            multistep_ppl="multistep_ppl.json",
            ramulator_replays="ramulator_quant.json",
            rtl_sources=["kv_shard_int8.sv", "tb_int8.sv"],
            scripts=["eval_kv_quant.py", "eval_multistep_ppl.py", "replay_quant.cpp", "run_ramulator_quant.py", "prepare_int8.py", "build_summary.py"],
        ),
    )
    out_path = KV_DIR / "results.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_path}")
    print(f"Verilator INT8 w8  ops: {w8_ops['cycles']} cyc ({w8_ops['modeled_us_at_500_mhz']} us), "
          f"vs FP16 NMC={rtl_verified['w8']['speedup_vs_fp16_nmc']}x, fair vs INT8 Central={rtl_verified['w8']['fair_speedup_vs_int8_central']}x")
    print(f"Verilator INT8 w16 ops: {w16_ops['cycles']} cyc ({w16_ops['modeled_us_at_500_mhz']} us), "
          f"vs FP16 NMC={rtl_verified['w16']['speedup_vs_fp16_nmc']}x, fair vs INT8 Central={rtl_verified['w16']['fair_speedup_vs_int8_central']}x")


if __name__ == "__main__":
    main()
