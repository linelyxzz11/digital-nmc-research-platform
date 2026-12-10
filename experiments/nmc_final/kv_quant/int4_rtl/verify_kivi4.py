"""Verify KIVI-INT4 Verilator RTL outputs against FP64 oracle, KIVI-INT4 SW ref, and +STRESS bit-exactness."""
import csv
import json
import re
from pathlib import Path
import numpy as np

INT4_DIR = Path(__file__).resolve().parents[2] / "kv_quant/int4_rtl"
OUT_ROOT = Path("/tmp/nmc_kv_quant_int4")


def parse_case(case_dir: Path):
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
    metrics["root_and_delivery_cycles"] = metrics["cycles"] - max(metrics["done0"], metrics["done1"])
    metrics["vs_fp64_max_abs"] = float(np.max(np.abs(diff_fp64)))
    metrics["vs_fp64_rel_l2"] = float(np.linalg.norm(diff_fp64) / np.linalg.norm(ref))
    metrics["vs_kivi4_sw_max_abs"] = float(np.max(np.abs(diff_qref)))
    metrics["vs_kivi4_sw_rel_l2"] = float(np.linalg.norm(diff_qref) / np.linalg.norm(qref))
    return metrics, q24


def main():
    fp16_nmc_us = 254.022
    fp16_central_us = 722.016
    kivi4_central_us = 169.440  # From ramulator_quant.json (10,532 bursts @ 4 GB/s + Q/out/append)

    w16_ops, w16_ops_q = parse_case(OUT_ROOT / "w16_operations")
    w16_inv, w16_inv_q = parse_case(OUT_ROOT / "w16_inventory")
    w16_str, w16_str_q = parse_case(OUT_ROOT / "w16_operations_stress")

    st8_ops, st8_ops_q = parse_case(OUT_ROOT / "staggered_w8_operations")
    st8_inv, st8_inv_q = parse_case(OUT_ROOT / "staggered_w8_inventory")
    st8_str, st8_str_q = parse_case(OUT_ROOT / "staggered_w8_operations_stress")

    st16_ops, st16_ops_q = parse_case(OUT_ROOT / "staggered_w16_operations")
    st16_inv, st16_inv_q = parse_case(OUT_ROOT / "staggered_w16_inventory")

    # Cross-schedule & stress bit-exactness checks
    checks = dict(
        w16_ops_vs_stress=int(np.sum(w16_ops_q == w16_str_q)),
        staggered_w8_ops_vs_stress=int(np.sum(st8_ops_q == st8_str_q)),
        w16_vs_staggered_w8_ops=int(np.sum(w16_ops_q == st8_ops_q)),
        w16_vs_staggered_w16_ops=int(np.sum(w16_ops_q == st16_ops_q)),
        w16_vs_staggered_w8_inv=int(np.sum(w16_inv_q == st8_inv_q)),
        w16_vs_staggered_w16_inv=int(np.sum(w16_inv_q == st16_inv_q)),
    )
    for k, v in checks.items():
        assert v == 576, f"Bit-exactness failure in {k}: {v}/576"

    def pack_cfg(name, ops, inv, stress=None):
        us = ops["modeled_us_at_500_mhz"]
        d = dict(
            name=name,
            operations=ops,
            inventory_stress=inv,
            speedup_vs_fp16_nmc=round(fp16_nmc_us / us, 3),
            speedup_vs_fp16_central=round(fp16_central_us / us, 3),
            fair_speedup_vs_kivi4_central=round(kivi4_central_us / us, 3),
        )
        if stress is not None:
            d["operations_stress"] = stress
        return d

    summary = dict(
        scope="Stacked KIVI-INT4 (Ch64-K / g32-V + 4 FP16 sinks) end-to-end Verilator + Ramulator DDR4-1600K RTL",
        architecture=(
            "2x kv_shard_kivi4.sv (3-stage II=1 DEQUANT->DOT->UPDATE, ping-pong 2x192B buffers, "
            "ZERO chained multipliers, 9 cyc/tok compute) + rtl_opt/kv_root.sv (616-cyc radix-4 pipelined Root) "
            "+ dram_sched staggered open-row 64B/256B BG-striping with causal Q-ingress prefetch & Bank-15 append."
        ),
        kv_format="228 B/tok (96B K_u4 + 96B V_u4 + 12B K-tile-64 meta + 24B V-g32 meta), 1,140 warm / 2,956 cold, 10,532 bursts (4.28x DRAM reduction vs FP16)",
        baselines=dict(
            fp16_nmc_cycles=127011,
            fp16_nmc_us=fp16_nmc_us,
            fp16_central_us=fp16_central_us,
            kivi4_central_us=kivi4_central_us,
        ),
        bit_exact_q24_checks=checks,
        configurations=dict(
            page_interleaved_w16=pack_cfg("kivi4_page_interleaved_w16", w16_ops, w16_inv, w16_str),
            staggered64B_overlap_w8=pack_cfg("kivi4_staggered64B_overlap_w8", st8_ops, st8_inv, st8_str),
            staggered256B_overlap_w16=pack_cfg("kivi4_staggered256B_overlap_w16", st16_ops, st16_inv),
        ),
    )
    out_path = INT4_DIR / "results.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_path}")
    for cname, c in summary["configurations"].items():
        ops = c["operations"]
        print(
            f"{cname:28s}: {ops['cycles']:5d} cyc ({ops['modeled_us_at_500_mhz']:6.3f} us) | "
            f"done0={ops['done0']} done1={ops['done1']} root={ops['root_and_delivery_cycles']} | "
            f"staged={ops['max_staged_bytes']} B | "
            f"vsFP16NMC={c['speedup_vs_fp16_nmc']:.2f}x | vsFP16Cent={c['speedup_vs_fp16_central']:.2f}x | "
            f"fairVsKIVI4Cent={c['fair_speedup_vs_kivi4_central']:.2f}x | "
            f"vs_KIVI4_SW={ops['vs_kivi4_sw_max_abs']:.2e} vs_FP64={ops['vs_fp64_max_abs']:.2e}"
        )


if __name__ == "__main__":
    main()
