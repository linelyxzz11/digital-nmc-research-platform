#!/usr/bin/env python3
"""Yosys structural synthesis & critical-path (LTP) runner for Codex Blocker B1.

Lowers SystemVerilog package/unpacked-port constructs into semantically identical
Yosys-compatible SV in /tmp/nmc_b1_sta/yosys_src/ without touching any source RTL,
then runs Xilinx UltraScale+ (xcup: DSP48E2, CARRY8, LUT6, FDRE) synthesis and
longest-topological-path (ltp) analysis on all target modules.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
BASE_DIR = WORKSPACE / "baselines/kv_attention_rtl"
AUTO_DIR = WORKSPACE
TMP_DIR = Path("/tmp/nmc_b1_sta")

INTEGER_EXP = [
    16777216, 6171993, 2270549, 835288, 307285, 113044, 41587, 15299,
    5628, 2070, 762, 280, 103, 38, 14, 5,
    2, 1, 0, 0, 0, 0, 0, 0,
    0,
]

FRACTION_EXP = [
    16777216, 16517109, 16261035, 16008931, 15760736, 15516388, 15275829, 15038999,
    14805841, 14576298, 14350313, 14127832, 13908801, 13693165, 13480872, 13271870,
    13066109, 12863538, 12664107, 12467768, 12274473, 12084175, 11896828, 11712384,
    11530801, 11352032, 11176035, 11002767, 10832185, 10664247, 10498913, 10336143,
    10175896, 10018133, 9862816, 9709908, 9559370, 9411165, 9265259, 9121614,
    8980197, 8840972, 8703905, 8568963, 8436114, 8305324, 8176562, 8049796,
    7924996, 7802130, 7681169, 7562084, 7444844, 7329423, 7215791, 7103920,
    6993784, 6885356, 6778608, 6673515, 6570052, 6468193, 6367913, 6269188,
    6171993,
]


def make_kv_math_inline() -> str:
    int_cases = "\n".join(
        f"            5'd{i}: integer_exp_lut = 25'd{v};" for i, v in enumerate(INTEGER_EXP)
    )
    frac_cases = "\n".join(
        f"            7'd{i}: fraction_exp_lut = 25'd{v};" for i, v in enumerate(FRACTION_EXP)
    )
    return f"""    localparam [24:0] ONE = 25'd16777216;

    function automatic [24:0] integer_exp_lut(input [4:0] idx);
        case (idx)
{int_cases}
            default: integer_exp_lut = 25'd0;
        endcase
    endfunction

    function automatic [24:0] fraction_exp_lut(input [6:0] idx);
        case (idx)
{frac_cases}
            default: fraction_exp_lut = 25'd0;
        endcase
    endfunction

    function automatic signed [63:0] half_q24(input [15:0] x);
        reg [10:0] mantissa;
        reg [4:0] shift;
        reg signed [63:0] value;
        begin
            mantissa = {{(|x[14:10]), x[9:0]}};
            shift = (x[14:10] == 5'd0) ? 5'd0 : (x[14:10] - 5'd1);
            value = {{53'b0, mantissa}} <<< shift;
            half_q24 = x[15] ? -value : value;
        end
    endfunction

    function automatic [10:0] half_mantissa(input [15:0] x);
        half_mantissa = {{(|x[14:10]), x[9:0]}};
    endfunction

    function automatic [4:0] half_shift(input [15:0] x);
        half_shift = (x[14:10] == 5'd0) ? 5'd0 : (x[14:10] - 5'd1);
    endfunction

    function automatic [24:0] exp_neg(input [32:0] x);
        reg [24:0] left, right, interp;
        reg [35:0] correction;
        reg [49:0] scaled;
        reg [6:0] fraction;
        begin
            if (x >= (33'd24 << 16)) begin
                exp_neg = 25'd0;
            end else begin
                fraction = {{1'b0, x[15:10]}};
                left = fraction_exp_lut(fraction);
                right = fraction_exp_lut(fraction + 7'd1);
                correction = ({{11'b0, left}} - {{11'b0, right}}) * x[9:0] + 36'd512;
                interp = left - correction[34:10];
                scaled = interp * integer_exp_lut(x[20:16]) + (50'd1 << 23);
                exp_neg = scaled[48:24];
            end
        end
    endfunction

    function automatic signed [63:0] scale_q24(input signed [63:0] x, input [24:0] w);
        reg signed [89:0] product;
        begin
            product = x * $signed({{1'b0, w}});
            scale_q24 = (product + (90'sd1 <<< 23)) >>> 24;
        end
    endfunction
"""


def lower_sv_for_yosys(src_path: Path, out_path: Path) -> Path:
    """Lower SV package types and unpacked array ports for Yosys read_verilog -sv."""
    text = src_path.read_text()

    # Replace kv_math:: qualified port types
    text = text.replace("kv_math::score_t", "logic signed [31:0]")
    text = text.replace("kv_math::q24_t", "logic signed [63:0]")
    text = text.replace("kv_math::weight_t", "logic [24:0]")
    text = text.replace("kv_math::dot_t", "logic signed [89:0]")

    # Replace unpacked query port: input logic [1023:0] query[0:8] -> packed [9*1024-1:0] query_flat
    has_query_port = "input  logic [1023:0] query[0:8]" in text
    if has_query_port:
        text = text.replace(
            "input  logic [1023:0] query[0:8]",
            "input  logic [9215:0] query_flat",
        )

    # Inline kv_math functions where `import kv_math::*;` appears
    inline_block = (
        "    typedef logic signed [63:0] q24_t;\n"
        "    typedef logic signed [31:0] score_t;\n"
        "    typedef logic [24:0] weight_t;\n"
        "    typedef logic signed [89:0] dot_t;\n"
        + make_kv_math_inline()
    )
    if has_query_port:
        inline_block += (
            "    wire [1023:0] query [0:8];\n"
            "    genvar qh_i;\n"
            "    generate for (qh_i = 0; qh_i < 9; qh_i = qh_i + 1) begin : q_unpack\n"
            "        assign query[qh_i] = query_flat[1024*qh_i +: 1024];\n"
            "    end endgenerate\n"
        )
    text = text.replace("    import kv_math::*;", inline_block)

    # Yosys doesn't like 2'(x), 4'(x), 33'(x), 128'(x), int'(x), score_t'(x), q24_t'(x), dot_t'(x), weight_t'(x)
    # Replace specific casts used in these 4 modules cleanly
    text = re.sub(r"\bint'\(([^)]+)\)", r"\1", text)
    text = re.sub(r"FRACTION_EXP\[([^\[\]]+(?:\[[^\]]+\])?[^\[\]]*)\]", r"fraction_exp_lut(\1)", text)
    text = re.sub(r"INTEGER_EXP\[([^\[\]]+(?:\[[^\]]+\])?[^\[\]]*)\]", r"integer_exp_lut(\1)", text)
    text = re.sub(r"\b2'\(([^)]+)\)", r"(\1)", text)
    text = re.sub(r"\b4'\(([^)]+)\)", r"(\1)", text)
    text = re.sub(r"\b33'\(([^)]+)\)", r"{{\1[31], \1}}", text)
    text = re.sub(r"\b36'\(([^)]+)\)", r"{11'b0, \1}", text)
    text = re.sub(r"\b128'\(([^)]+)\)", r"{63'b0, \1}", text)
    text = re.sub(r"\bq24_t'\(([^)]+)\)", r"(\1)", text)
    text = re.sub(r"\bdot_t'\(([^)]+)\)", r"(\1)", text)
    text = re.sub(r"\bscore_t'\(([^)]+)\)", r"(\1)", text)
    text = re.sub(r"\bweight_t'\(([^)]+)\)", r"(\1)", text)

    # Yosys doesn't support `for (int h = 0; ...)` inside always_ff without integer declaration
    # Replace `for (int j = 0;` -> declare `integer j, h;` at module scope
    if "for (int " in text:
        text = text.replace(
            "    always_ff @(posedge clk) begin",
            "    integer h, j;\n    always_ff @(posedge clk) begin",
        )
        text = text.replace("for (int h = 0; h < 9; h++)", "for (h = 0; h < 9; h = h + 1)")
        text = text.replace("for (int j = 0; j < 64; j++)", "for (j = 0; j < 64; j = j + 1)")

    # Yosys: `for (genvar lane = 0;` -> `genvar lane; generate for (lane = 0;`
    # Better: replace `for (genvar X = ...)` with `generate for (genvar X = ...)`? Yosys supports genvar inside generate or outside
    # Actually Yosys 0.67 supports `for (genvar ...)` directly, let's verify!
    # Also `<= '0;` -> `<= 0;`
    text = text.replace("<= '0;", "<= 0;")

    # Yosys doesn't support `typedef enum logic [1:0] {WAIT, RUN, DONE} root_state_t;` cleanly in some passes -> localparam
    text = text.replace(
        "typedef enum logic [1:0] {WAIT, RUN, DONE} root_state_t;\n    root_state_t rstate;",
        "localparam [1:0] WAIT = 2'd0, RUN = 2'd1, DONE = 2'd2;\n    logic [1:0] rstate;",
    )
    text = text.replace("localparam int ", "localparam integer ")
    # Yosys SV function body needs begin..end and function-name assignment instead of return
    text = text.replace(
        """        logic [14:0] scaled_mant;
        q24_t term, zp_q24;
        scaled_mant = {11'b0, u4} * {4'b0, half_mantissa(sc_fp16)};
        term = ({49'b0, scaled_mant}) <<< half_shift(sc_fp16);
        if (sc_fp16[15]) term = -term;
        zp_q24 = half_q24(zp_fp16);
        return term + zp_q24;""",
        """        reg [14:0] scaled_mant;
        reg signed [63:0] term, zp_q24;
        begin
            scaled_mant = {11'b0, u4} * {4'b0, half_mantissa(sc_fp16)};
            term = ({49'b0, scaled_mant}) <<< half_shift(sc_fp16);
            if (sc_fp16[15]) term = -term;
            zp_q24 = half_q24(zp_fp16);
            dequant_u4_q24 = term + zp_q24;
        end""",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text)
    return out_path


def run_yosys(sv_path: Path, top: str, mode: str = "xcup", noabc: bool = False) -> dict:
    """Run Yosys synthesis + register-to-register ltp and parse cell counts and critical path."""
    t0 = time.time()
    stat_file = TMP_DIR / f"{top}_{mode}_stat.json"
    ltp_file = TMP_DIR / f"{top}_{mode}_ltp.txt"
    if mode == "xcup":
        script = (
            f"read_verilog -sv {sv_path}; "
            f"hierarchy -check -top {top}; "
            f"synth_xilinx -family xcup -top {top}; "
            f"tee -q -o {stat_file} stat -json; "
            f"tee -q -o {ltp_file} ltp * t:FDRE %d t:FDSE %d t:FDCE %d t:FDPE %d"
        )
    elif mode == "generic":
        script = (
            f"read_verilog -sv {sv_path}; "
            f"hierarchy -check -top {top}; "
            f"synth -top {top}; "
            f"abc -lut 6; "
            f"tee -q -o {stat_file} stat -json; "
            f"tee -q -o {ltp_file} ltp -noff"
        )
    else:
        raise ValueError(mode)

    res = subprocess.run(
        ["yosys", "-q", "-p", script],
        capture_output=True,
        text=True,
    )
    dt = time.time() - t0
    if res.returncode != 0:
        return {
            "top": top,
            "mode": mode,
            "ok": False,
            "elapsed_s": round(dt, 2),
            "stderr": res.stderr[-2000:],
            "stdout": res.stdout[-1000:],
        }

    stat_data = json.loads(stat_file.read_text()) if stat_file.exists() else {}
    ltp_text = ltp_file.read_text() if ltp_file.exists() else ""

    # Parse `ltp` output: "Longest topological path in <top> (length=N):"
    ltp_len = None
    ltp_lines = []
    m_ltp = re.search(r"Longest topological path in .*?\(length=(\d+)\):(.*)", ltp_text, re.DOTALL)
    if m_ltp:
        ltp_len = int(m_ltp.group(1))
        ltp_lines = [l.strip() for l in m_ltp.group(2).strip().splitlines() if l.strip()]

    mod_stats = stat_data.get("modules", {}).get(f"\\{top}", {})
    cells = mod_stats.get("num_cells_by_type", {})

    # Summarize Xilinx cell categories
    luts = sum(v for k, v in cells.items() if k.startswith("LUT"))
    invs = cells.get("INV", 0)
    ffs = sum(v for k, v in cells.items() if k.startswith("FD"))
    dsps = sum(v for k, v in cells.items() if "DSP48" in k)
    carries = sum(v for k, v in cells.items() if "CARRY" in k)
    muxes = sum(v for k, v in cells.items() if k.startswith("MUXF"))
    rams = sum(v for k, v in cells.items() if "RAM" in k or "SRL" in k)

    # Classify hops along the critical path from Yosys cell instance names
    cp_hops = {"DSP48E2": 0, "CARRY": 0, "LUT": 0, "MUXF": 0, "IOBUF": 0, "OTHER": 0}
    for line in ltp_lines:
        m_cell = re.search(r"via\s+(\S+)\)", line)
        if not m_cell:
            continue
        cname = m_cell.group(1)
        if "dsp" in cname.lower() or "mul" in cname.lower():
            cp_hops["DSP48E2"] += 1
        elif "carry" in cname.lower():
            cp_hops["CARRY"] += 1
        elif "muxf" in cname.lower():
            cp_hops["MUXF"] += 1
        elif "iopadmap" in cname.lower():
            cp_hops["IOBUF"] += 1
        elif "abc" in cname.lower() or "lut" in cname.lower() or "techmap" in cname.lower():
            cp_hops["LUT"] += 1
        else:
            cp_hops["OTHER"] += 1

    return {
        "top": top,
        "mode": mode,
        "ok": True,
        "elapsed_s": round(dt, 2),
        "num_cells": mod_stats.get("num_cells", 0),
        "summary": {
            "LUT": luts,
            "INV": invs,
            "FF": ffs,
            "DSP48E2": dsps,
            "CARRY4": carries,
            "MUXF": muxes,
            "RAM_SRL": rams,
        },
        "cells_by_type": cells,
        "ltp_length": ltp_len,
        "critical_path_hops": cp_hops,
        "critical_path_endpoints": {
            "start": ltp_lines[0] if ltp_lines else None,
            "end": ltp_lines[-1] if ltp_lines else None,
        },
        "critical_path_trace": ltp_lines,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--module", default="kv_root", choices=["kv_root", "kv_shard", "kv_shard_int8_opt", "kv_shard_kivi4", "all"])
    p.add_argument("--mode", default="xcup", choices=["xcup", "generic"])
    p.add_argument("--noabc", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    targets = {
        "kv_root": AUTO_DIR / "rtl_opt" / "kv_root.sv",
        "kv_shard": AUTO_DIR / "rtl_opt" / "kv_shard.sv",
        "kv_shard_int8_opt": AUTO_DIR / "integrated_rtl" / "kv_shard_int8_opt.sv",
        "kv_shard_kivi4": AUTO_DIR / "kv_quant" / "int4_rtl" / "kv_shard_kivi4.sv",
    }

    mods = list(targets.keys()) if args.module == "all" else [args.module]
    results = {}
    for m in mods:
        out_sv = TMP_DIR / "yosys_src" / f"{m}.sv"
        lower_sv_for_yosys(targets[m], out_sv)
        print(f"Synthesizing {m} ({args.mode}, noabc={args.noabc})...", flush=True)
        r = run_yosys(out_sv, m, mode=args.mode, noabc=args.noabc)
        results[m] = r
        if not r["ok"]:
            print(f"FAILED {m}:\n{r['stderr']}", file=sys.stderr)
        else:
            print(
                f"  OK in {r['elapsed_s']}s | LUT={r['summary']['LUT']} FF={r['summary']['FF']} "
                f"DSP48E2={r['summary']['DSP48E2']} CARRY4={r['summary']['CARRY4']} | "
                f"LTP={r['ltp_length']} ({r['critical_path_hops']})",
                flush=True,
            )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
