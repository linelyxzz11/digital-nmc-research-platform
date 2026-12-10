#!/usr/bin/env python3
"""Exact Xilinx UltraScale+ (xcup) full-ABC synthesis & register-to-register LTP
for every critical datapath stage in the 4 NMC attention modules (baseline vs pipelined).

Each micro-module wraps the exact combinational logic of a stage between input and output
flip-flops so Yosys `synth_xilinx -family xcup` + `ltp` measures exact DSP48E2, CARRY4,
LUT6, and FDRE counts and exact reg-to-reg topological depth without IOBUF distortion.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yosys_synth as ys

SUB_DIR = ys.TMP_DIR / "subpaths"

SV_MODULES = {
    # 1. Baseline UPDATE stage (shared across FP16, INT8, KIVI4 shards):
    #    score/max cmp/sub -> exp_neg (2 serial muls) -> factor -> PV 64x25 mul -> round + acc
    "shard_update_base": """
module shard_update_base(
    input  logic clk,
    input  logic signed [31:0] score_in, max_in,
    input  logic signed [63:0] den_in, v_in, old_num_in,
    output logic signed [63:0] next_num_out, next_den_out
);
    import kv_math::*;
    score_t score, cur_max;
    q24_t den, v, old_num;
    always_ff @(posedge clk) begin
        score   <= score_in;
        cur_max <= max_in;
        den     <= den_in;
        v       <= v_in;
        old_num <= old_num_in;
    end
    wire raises_max   = score > cur_max;
    wire replaces_max = (den == 0) || raises_max;
    wire weight_t factor = (den == 0) ? 25'd0 :
        exp_neg(raises_max ?
            $unsigned(33'(score) - 33'(cur_max)) :
            $unsigned(33'(cur_max) - 33'(score)));
    wire q24_t lhs = replaces_max ? old_num : v;
    wire signed [25:0] rhs = $signed({1'b0, factor});
    wire dot_t product = lhs * rhs;
    wire q24_t next_num = q24_t'((product + (90'sd1 <<< 23)) >>> 24) + (replaces_max ? v : old_num);
    wire q24_t next_den = replaces_max ? (scale_q24(den, factor) + q24_t'(ONE)) : (den + q24_t'(factor));
    always_ff @(posedge clk) begin
        next_num_out <= next_num;
        next_den_out <= next_den;
    end
endmodule
""",
    # 2. Pipelined UPDATE stage (5 stages U0..U4, identical arithmetic, 576/576 bit-exact):
    "shard_update_pipe": """
module shard_update_pipe(
    input  logic clk,
    input  logic inited_in,
    input  logic signed [31:0] score_in, max_in,
    input  logic signed [63:0] den_in, v_in, old_num_in,
    output logic signed [63:0] next_num_out, next_den_out
);
    import kv_math::*;
    // U0 inputs
    logic inited;
    score_t u0_score, u0_max;
    q24_t u0_den, u0_v, u0_old;
    // U1..U4 regs
    logic u1_rep, u1_zero; weight_t u1_left, u1_right, u1_int_exp; logic [9:0] u1_frac_lo;
    q24_t u1_den, u1_v, u1_old;
    logic u2_rep, u2_zero; weight_t u2_interp, u2_int_exp;
    q24_t u2_den, u2_v, u2_old;
    logic u3_rep; weight_t u3_factor;
    q24_t u3_den, u3_v, u3_old;
    logic u4_rep; weight_t u4_factor;
    q24_t u4_den_old, u4_pv_addend;
    dot_t u4_den_prod, u4_pv_prod;

    // U0
    wire u0_raises = u0_score > u0_max;
    wire u0_rep_c  = !inited || u0_raises;
    wire [32:0] u0_delta = u0_raises ? $unsigned(33'(u0_score) - 33'(u0_max))
                                     : $unsigned(33'(u0_max) - 33'(u0_score));
    wire u0_zero_c = !inited || (u0_delta >= (33'd24 << 16));
    // U1
    wire [35:0] u1_corr_c = (36'(u1_left) - 36'(u1_right)) * u1_frac_lo + 36'd512;
    wire weight_t u1_interp_c = u1_left - weight_t'(u1_corr_c >> 10);
    // U2
    wire [49:0] u2_scaled_c = u2_interp * u2_int_exp + (50'd1 << 23);
    wire weight_t u2_factor_c = u2_zero ? 25'd0 : weight_t'(u2_scaled_c >> 24);
    // U3
    wire signed [25:0] u3_rhs = $signed({1'b0, u3_factor});
    wire q24_t u3_lhs = u3_rep ? u3_old : u3_v;
    wire dot_t u3_pv_prod_c = u3_lhs * u3_rhs;
    wire dot_t u3_den_prod_c = u3_den * u3_rhs;
    wire q24_t u3_addend_c = u3_rep ? u3_v : u3_old;
    // U4
    wire q24_t u4_num_c = q24_t'((u4_pv_prod + (90'sd1 <<< 23)) >>> 24) + u4_pv_addend;
    wire q24_t u4_den_c = u4_rep ? (q24_t'((u4_den_prod + (90'sd1 <<< 23)) >>> 24) + q24_t'(ONE))
                                 : (u4_den_old + q24_t'(u4_factor));

    always_ff @(posedge clk) begin
        inited <= inited_in; u0_score <= score_in; u0_max <= max_in;
        u0_den <= den_in; u0_v <= v_in; u0_old <= old_num_in;
        u1_rep <= u0_rep_c; u1_zero <= u0_zero_c;
        u1_left <= FRACTION_EXP[int'(u0_delta[15:10])];
        u1_right <= FRACTION_EXP[int'(u0_delta[15:10]) + 1];
        u1_int_exp <= u0_zero_c ? 25'd0 : INTEGER_EXP[int'(u0_delta[20:16])];
        u1_frac_lo <= u0_delta[9:0];
        u1_den <= u0_den; u1_v <= u0_v; u1_old <= u0_old;
        u2_rep <= u1_rep; u2_zero <= u1_zero; u2_interp <= u1_interp_c; u2_int_exp <= u1_int_exp;
        u2_den <= u1_den; u2_v <= u1_v; u2_old <= u1_old;
        u3_rep <= u2_rep; u3_factor <= u2_factor_c;
        u3_den <= u2_den; u3_v <= u2_v; u3_old <= u2_old;
        u4_rep <= u3_rep; u4_factor <= u3_factor; u4_den_old <= u3_den;
        u4_den_prod <= u3_den_prod_c; u4_pv_prod <= u3_pv_prod_c; u4_pv_addend <= u3_addend_c;
        next_num_out <= u4_num_c; next_den_out <= u4_den_c;
    end
endmodule
""",
    # 3. Baseline 6-level 90-bit DOT adder tree (64 inputs -> 1 score in 1 cycle)
    "dot_tree64_base": """
module dot_tree64_base(
    input  logic clk,
    input  logic [5759:0] lanes_in,
    output logic signed [31:0] score_out
);
    import kv_math::*;
    dot_t tree [0:126];
    for (genvar i = 0; i < 64; i = i + 1) begin : reg_in
        always_ff @(posedge clk) tree[63 + i] <= lanes_in[90*i +: 90];
    end
    for (genvar n = 0; n < 63; n = n + 1) begin : red
        assign tree[n] = tree[2*n + 1] + tree[2*n + 2];
    end
    always_ff @(posedge clk) begin
        score_out <= score_t'((tree[0] + (90'sd1 <<< 34)) >>> 35);
    end
endmodule
""",
    # 4. Pipelined 6-level 90-bit DOT adder tree (split 3+3 levels across 2 cycles)
    "dot_tree64_pipe": """
module dot_tree64_pipe(
    input  logic clk,
    input  logic [5759:0] lanes_in,
    output logic signed [31:0] score_out
);
    import kv_math::*;
    dot_t d1 [0:63];
    dot_t l1 [0:31];
    dot_t l2 [0:15];
    dot_t l3 [0:7];
    dot_t d2 [0:7];
    dot_t l4 [0:3];
    dot_t l5 [0:1];
    dot_t root;
    for (genvar i = 0; i < 64; i = i + 1) begin : reg_in
        always_ff @(posedge clk) d1[i] <= lanes_in[90*i +: 90];
    end
    for (genvar i = 0; i < 32; i = i + 1) begin : r1 assign l1[i] = d1[2*i] + d1[2*i+1]; end
    for (genvar i = 0; i < 16; i = i + 1) begin : r2 assign l2[i] = l1[2*i] + l1[2*i+1]; end
    for (genvar i = 0; i < 8;  i = i + 1) begin : r3 assign l3[i] = l2[2*i] + l2[2*i+1]; end
    for (genvar i = 0; i < 8;  i = i + 1) begin : reg_mid
        always_ff @(posedge clk) d2[i] <= l3[i];
    end
    for (genvar i = 0; i < 4;  i = i + 1) begin : r4 assign l4[i] = d2[2*i] + d2[2*i+1]; end
    for (genvar i = 0; i < 2;  i = i + 1) begin : r5 assign l5[i] = l4[2*i] + l4[2*i+1]; end
    assign root = l5[0] + l5[1];
    always_ff @(posedge clk) begin
        score_out <= score_t'((root + (90'sd1 <<< 34)) >>> 35);
    end
endmodule
""",
    # 5. INT8 SCALE_K stage (baseline: 90x11 mul + shift + neg + round in 1 cycle)
    "int8_scale_k_base": """
module int8_scale_k_base(
    input  logic clk,
    input  logic signed [89:0] dot_in,
    input  logic [15:0] scale_k_in,
    output logic signed [31:0] score_out
);
    import kv_math::*;
    dot_t s1_dot_sum;
    logic [15:0] scale_k_fp16;
    always_ff @(posedge clk) begin
        s1_dot_sum   <= dot_in;
        scale_k_fp16 <= scale_k_in;
    end
    wire signed [101:0] scaled_dot_raw =
        ($signed(s1_dot_sum) * $signed({1'b0, half_mantissa(scale_k_fp16)})) <<< half_shift(scale_k_fp16);
    wire signed [101:0] scaled_dot = scale_k_fp16[15] ? -scaled_dot_raw : scaled_dot_raw;
    always_ff @(posedge clk) begin
        score_out <= score_t'((scaled_dot + (102'sd1 <<< 34)) >>> 35);
    end
endmodule
""",
    # 6. INT8 SCALE_K stage (pipelined: S1a mul -> S1b shift+sign+round)
    "int8_scale_k_pipe": """
module int8_scale_k_pipe(
    input  logic clk,
    input  logic signed [89:0] dot_in,
    input  logic [15:0] scale_k_in,
    output logic signed [31:0] score_out
);
    import kv_math::*;
    dot_t s1a_dot;
    logic [15:0] s1a_sk;
    logic signed [101:0] s1b_prod;
    logic s1b_sign;
    logic [4:0] s1b_shift;
    always_ff @(posedge clk) begin
        s1a_dot   <= dot_in;
        s1a_sk    <= scale_k_in;
        s1b_prod  <= $signed(s1a_dot) * $signed({1'b0, half_mantissa(s1a_sk)});
        s1b_sign  <= s1a_sk[15];
        s1b_shift <= (s1a_sk[14:10] == 5'd0) ? 5'd0 : (s1a_sk[14:10] - 5'd1);
    end
    wire signed [101:0] s1b_sh = s1b_prod <<< s1b_shift;
    wire signed [101:0] s1b_sc = s1b_sign ? -s1b_sh : s1b_sh;
    always_ff @(posedge clk) begin
        score_out <= score_t'((s1b_sc + (102'sd1 <<< 34)) >>> 35);
    end
endmodule
""",
    # 7. KIVI4 DOT single lane (64x11 mul + shift + neg)
    "kivi4_dot_lane": """
module kivi4_dot_lane(
    input  logic clk,
    input  logic signed [63:0] k_in,
    input  logic [15:0] q_in,
    output logic signed [89:0] lane_out
);
    import kv_math::*;
    q24_t k_r; logic [15:0] q_r;
    always_ff @(posedge clk) begin k_r <= k_in; q_r <= q_in; end
    wire dot_t prod_raw = $signed(k_r) * $signed({1'b0, half_mantissa(q_r)});
    wire dot_t prod_sh  = prod_raw <<< half_shift(q_r);
    always_ff @(posedge clk) lane_out <= q_r[15] ? -prod_sh : prod_sh;
endmodule
""",
    # 8. Root radix-4 vs radix-2 reciprocal step
    "root_recip_r4": """
module root_recip_r4(
    input  logic clk,
    input  logic [63:0] rem_in, div_in,
    output logic [63:0] rem_out,
    output logic [1:0]  bits_out
);
    logic [63:0] rem, div;
    always_ff @(posedge clk) begin rem <= rem_in; div <= div_in; end
    wire [64:0] trial_a = {rem, 1'b0};
    wire        bit_a   = (trial_a >= {1'b0, div});
    wire [64:0] rem_a   = bit_a ? (trial_a - {1'b0, div}) : trial_a;
    wire [64:0] trial_b = {rem_a[63:0], 1'b0};
    wire        bit_b   = (trial_b >= {1'b0, div});
    wire [64:0] rem_b   = bit_b ? (trial_b - {1'b0, div}) : trial_b;
    always_ff @(posedge clk) begin rem_out <= rem_b[63:0]; bits_out <= {bit_a, bit_b}; end
endmodule
""",
    "root_recip_r2": """
module root_recip_r2(
    input  logic clk,
    input  logic [63:0] rem_in, div_in,
    output logic [63:0] rem_out,
    output logic        bit_out
);
    logic [63:0] rem, div;
    always_ff @(posedge clk) begin rem <= rem_in; div <= div_in; end
    wire [64:0] trial_a = {rem, 1'b0};
    wire        bit_a   = (trial_a >= {1'b0, div});
    wire [64:0] rem_a   = bit_a ? (trial_a - {1'b0, div}) : trial_a;
    always_ff @(posedge clk) begin rem_out <= rem_a[63:0]; bit_out <= bit_a; end
endmodule
""",
}


def main():
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, sv in SV_MODULES.items():
        raw = SUB_DIR / f"{name}_raw.sv"
        low = SUB_DIR / f"{name}.sv"
        raw.write_text(sv.strip() + "\n")
        ys.lower_sv_for_yosys(raw, low)
        r = ys.run_yosys(low, name, mode="xcup")
        out[name] = r
        if not r["ok"]:
            print(f"FAIL {name}: {r['stderr']}", file=sys.stderr)
        else:
            s = r["summary"]
            print(
                f"{name:22s}: {r['elapsed_s']:5.1f}s | LUT={s['LUT']:5d} FF={s['FF']:5d} "
                f"DSP48E2={s['DSP48E2']:3d} CARRY4={s['CARRY4']:4d} | "
                f"LTP={r['ltp_length']:3d} hops={r['critical_path_hops']}",
                flush=True,
            )
    out_file = ys.TMP_DIR / "subpaths_xcup.json"
    out_file.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
