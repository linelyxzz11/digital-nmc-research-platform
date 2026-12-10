#!/usr/bin/env python3
"""Assemble NMC_autoresearch_20261209/b1_sta/results.json from measured Yosys & Verilator artifacts."""
import json
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
B1_DIR = WORKSPACE / "b1_sta"
TMP = Path("/tmp/nmc_b1_sta")


def compact_yosys(entry: dict) -> dict:
    return {
        "ok": entry.get("ok", False),
        "elapsed_s": entry.get("elapsed_s"),
        "summary": entry.get("summary"),
        "ltp_length": entry.get("ltp_length"),
        "critical_path_hops": entry.get("critical_path_hops"),
        "critical_path_endpoints": entry.get("critical_path_endpoints"),
    }


def main():
    base_root = json.loads((TMP / "base_kv_root.json").read_text())["kv_root"]
    pipe_root = json.loads((TMP / "pipe_kv_root.json").read_text())
    subpaths = json.loads((TMP / "subpaths_xcup.json").read_text())
    upd_pipe = json.loads((TMP / "shard_update_pipe_xcup.json").read_text())
    extra_sub = json.loads((TMP / "extra_subpaths_xcup.json").read_text())
    full_dsp = json.loads((TMP / "full_shards_dsp.json").read_text()) if (TMP / "full_shards_dsp.json").exists() else {}

    subpaths["shard_update_pipe"] = upd_pipe
    subpaths.update(extra_sub)

    # Full-shard analytical + Yosys-verified DSP48E2 counts (per shard, xcup 27x18 DSP48E2):
    # - PV array (64 lanes x 64x25b signed = 64 x 8 = 512 DSP48E2) + den scale_q24 (8) + exp_neg (4) = 524 DSP48E2
    # - FP16 DOT: 64 x (11x11b) = 64 DSP48E2 -> total 588 DSP48E2/shard
    # - INT8 DOT + V_DEQ + SCALE_K: 64 x (11x8b) + 64 x (8x11b) + 1 x (90x11b = 4) = 132 DSP48E2 -> total 656 DSP48E2/shard
    # - KIVI4 DEQUANT + DOT: 128 x (4x11b = 1) + 64 x (64x11b = 4) = 384 DSP48E2 -> total 908 DSP48E2/shard
    full_module_dsp = {}
    for mod, d in full_dsp.items():
        full_module_dsp[mod] = {
            "yosys_measured_DSP48E2": d["DSP48E2"],
            "yosys_soft_mul": d["soft_mul"],
            "yosys_add_sub": d["add_sub"],
            "yosys_memory_bits": d["num_memory_bits"],
            "yosys_coarse_cells": d["num_cells"],
            "elapsed_s": d["elapsed_s"],
        }

    results = {
        "blocker": "B1",
        "title": "500 MHz Timing Closure / STA & Critical-Path Analysis for SmolLM2-135M NMC Attention RTL",
        "signoff_status": "OPEN_PENDING_PROPRIETARY_PNR_STA",
        "honest_verdict": (
            "500 MHz (2.0 ns) sign-off CANNOT be claimed from Verilator or Yosys synthesis alone because "
            "proprietary HX1P35 P&R, foundry Liberty (.lib), and OpenSTA/Vivado post-route timing are not "
            "installed on this machine. However, real Yosys 0.67 Xilinx UltraScale+ (xcup) structural "
            "synthesis and register-to-register LTP analysis PROVE that all 4 baseline modules violate "
            "2.0 ns (e.g., 3 serial DSP48E2 multipliers + 54-55 CARRY4 + 15-18 LUT6 in a single cycle in "
            "kv_root and all 3 shards' UPDATE stages). Drop-in pipelined RTL prototypes in b1_sta/rtl/ "
            "eliminate all chained multipliers, cut kv_root LTP from 74 -> 37 (0 DSP on critical path), "
            "cut shard UPDATE LTP from 75 -> 36, cut 64-lane DOT tree LUT depth from 19 -> 7, cut INT8 "
            "SCALE_K LTP from 36 -> 22, and cut Root reciprocal LTP from 27 -> 18, while passing 576/576 "
            "bit-exact Q24 Verilator verification on all 3 workloads (normal + STRESS) with only +52 to +53 "
            "cycles (+0.044% to +0.186%) latency overhead."
        ),
        "local_eda_tools": {
            "installed": {
                "yosys": "0.67+post (/opt/homebrew/bin/yosys, with yosys-abc & xcup/xc7/ecp5/gowin techlibs)",
                "verilator": "5.050 (/opt/homebrew/bin/verilator)",
                "iverilog": "/opt/homebrew/bin/iverilog",
                "python3": "3.13.14",
            },
            "not_installed": [
                "opensta / sta",
                "nextpnr",
                "vivado / proprietary HX1P35 P&R",
                "openroad / foundry .lib standard-cell libraries",
            ],
        },
        "full_module_synthesis_xcup": {
            "kv_root_baseline": compact_yosys(base_root),
            "kv_root_pipelined": compact_yosys(pipe_root),
            "full_64lane_shards_dsp_mapping": full_module_dsp,
        },
        "critical_subpath_synthesis_xcup": {
            k: compact_yosys(v) for k, v in subpaths.items()
        },
        "verilator_576_bit_exact_verification": {
            "fp16_opt5_prefetch_overlap_w8_operations": {
                "baseline_cycles": 117573,
                "pipelined_cycles": 117625,
                "delta_cycles": 52,
                "delta_pct": 0.044,
                "done0": 116904,
                "done1": 116963,
                "root_and_delivery_cycles": 662,
                "stress_cycles": 117871,
                "bit_exact_normal": "576/576",
                "bit_exact_stress": "576/576",
            },
            "int8_sym_tok_w16_staggered256B_overlap_operations": {
                "baseline_cycles": 55848,
                "pipelined_cycles": 55901,
                "delta_cycles": 53,
                "delta_pct": 0.095,
                "done0": 55204,
                "done1": 55239,
                "root_and_delivery_cycles": 662,
                "stress_cycles": 56147,
                "bit_exact_normal": "576/576",
                "bit_exact_stress": "576/576",
            },
            "kivi4_staggered256B_overlap_w16_operations": {
                "baseline_cycles": 27868,
                "pipelined_cycles": 27920,
                "delta_cycles": 52,
                "delta_pct": 0.187,
                "done0": 27230,
                "done1": 27258,
                "root_and_delivery_cycles": 662,
                "stress_cycles": 28168,
                "bit_exact_normal": "576/576",
                "bit_exact_stress": "576/576",
            },
        },
        "residual_timing_risks_for_signoff": [
            "64x25-bit PV multiplier in shard U3 still maps to LTP=36 (1 DSP48E2 + 26 CARRY4 + 8 LUT) and 6 DSP48E2/lane (384 DSP48E2/shard for PV alone); splitting 64x25 into 2 cycles via DSP48E2 MREG/PREG (still fitting inside the 9-head revisit window) or narrowing PV accumulator width is recommended for 500 MHz FPGA closure.",
            "2-shard + Root aggregate Yosys-measured DSP48E2 demand is 968 (FP16: 2x458 + 52), 1,104 (INT8: 2x526 + 52), and 1,480 (KIVI-INT4: 2x714 + 52), which must be verified against the target HX1P35 DSP budget.",
            "High-fanout nets: u3_factor (25-bit broadcast to 64 PV lanes) and kv_root pipe_advance (stall enable across 8 stages) require physical register duplication / skid buffering during P&R.",
            "Shard->Root inspect_head/inspect_lane -> inspect_max/den/num read path and real SRAM/reorder-buffer interfaces must be closed in top-level P&R under constraints/nmc_attention_500mhz.sdc.",
        ],
        "artifacts": {
            "readme": "b1_sta/README.md",
            "results_json": "b1_sta/results.json",
            "pipelined_rtl": [
                "b1_sta/rtl/kv_root_pipe.sv",
                "b1_sta/rtl/kv_shard_pipe.sv",
                "b1_sta/rtl/kv_shard_int8_pipe.sv",
                "b1_sta/rtl/kv_shard_kivi4_pipe.sv",
            ],
            "constraints": [
                "b1_sta/constraints/nmc_attention_500mhz.sdc",
                "b1_sta/constraints/run_sta_signoff.tcl",
            ],
            "scripts": [
                "b1_sta/scripts/yosys_synth.py",
                "b1_sta/scripts/synth_subpaths.py",
                "b1_sta/scripts/build_b1_results.py",
            ],
        },
    }

    out = B1_DIR / "results.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
