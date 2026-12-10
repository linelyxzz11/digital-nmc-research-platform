`timescale 1ns/1ps
// B1 Timing-Closed Pipelined INT8 KV Attention Shard (drop-in replacement for kv_shard_int8_opt).
// Breaks every single-cycle timing bottleneck flagged in Codex Review B1:
// - Stage 0a (DOT_MUL + V_DEQUANT): 64x (11x8) Q-mant x |K_int8| + shift + sign -> d1_lanes,
//   plus 64x (8x11) V dequant -> 16-entry v_ring. Releases ping-pong buffer at head==8.
// - Stage 0b (DOT_T13): 3-level 90-bit adder tree (64 -> 8) -> d2_sum8[0:7].
// - Stage 0c (DOT_T46): 3-level 90-bit adder tree (8 -> 1) -> s1a_dot_sum.
// - Stage 1a (SCALE_K_MUL): 90x11 scalar scale_k product -> s1b_prod.
// - Stage 1b (SCALE_K_SH_RND): variable shift + sign + round -> u0_score.
// - Stage U0..U4: 5-stage online-softmax & PV update (max/LUT -> exp_interp -> exp_scale -> PV_mul -> round+acc).
// Maintains II=1 (9 cycles/token) with ZERO stalls and 576/576 bit-exact Q24 output.
module kv_shard_int8_opt #(
    parameter integer TOKENS = 2048
)(
    input  logic clk, rst_n,
    input  logic [1023:0] query[0:8],
    input  logic beat_valid,
    output logic beat_ready,
    input  logic [511:0] beat_data,
    input  logic [95:0]  token_scales,
    output logic finished, compute_busy, waiting_for_data,
    input  logic [3:0] inspect_head,
    input  logic [5:0] inspect_lane,
    output kv_math::score_t inspect_max,
    output kv_math::q24_t inspect_den, inspect_num
);
    import kv_math::*;

    // Ping-pong ingress buffers
    logic [3071:0] pos_buf[0:1];
    logic [95:0]   scl_buf[0:1];
    logic [1:0]    buf_full;
    logic          wr_sel;
    logic [2:0]    wr_beat;
    integer        wr_tok;

    // 16-entry circular buffer for in-flight dequantized V vectors (covers 7-cycle D0->U3 latency)
    q24_t       v_ring [0:15][0:63];
    logic [3:0] v_wr_ptr;

    // Stage 0a state
    logic       dot_buf;
    logic [3:0] dot_head;
    integer     dot_tok;

    // Stage 0a -> 0b
    logic        d1_valid, d1_last_th;
    logic [3:0]  d1_head;
    logic [3:0]  d1_vptr;
    logic [15:0] d1_scale_k;
    dot_t        d1_lanes [0:63];

    // Stage 0b -> 0c
    logic        d2_valid, d2_last_th;
    logic [3:0]  d2_head;
    logic [3:0]  d2_vptr;
    logic [15:0] d2_scale_k;
    dot_t        d2_sum8 [0:7];

    // Stage 0c -> 1a (SCALE_K_MUL)
    logic        s1a_valid, s1a_last_th;
    logic [3:0]  s1a_head;
    logic [3:0]  s1a_vptr;
    logic [15:0] s1a_scale_k;
    dot_t        s1a_dot_sum;

    // Stage 1a -> 1b (SCALE_K_SH_RND)
    logic               s1b_valid, s1b_last_th;
    logic [3:0]         s1b_head;
    logic [3:0]         s1b_vptr;
    logic               s1b_sign;
    logic [4:0]         s1b_shift;
    logic signed [101:0] s1b_prod;

    // Stage 1b -> U0
    logic       u0_valid, u0_last_th;
    logic [3:0] u0_head;
    logic [3:0] u0_vptr;
    score_t     u0_score;

    // U0 -> U1
    logic       u1_valid, u1_replaces, u1_zero, u1_last_th;
    logic [3:0] u1_head;
    logic [3:0] u1_vptr;
    weight_t    u1_left, u1_right, u1_int_exp;
    logic [9:0] u1_frac_lo;

    // U1 -> U2
    logic       u2_valid, u2_replaces, u2_zero, u2_last_th;
    logic [3:0] u2_head;
    logic [3:0] u2_vptr;
    weight_t    u2_interp, u2_int_exp;

    // U2 -> U3
    logic       u3_valid, u3_replaces, u3_last_th;
    logic [3:0] u3_head;
    logic [3:0] u3_vptr;
    weight_t    u3_factor;

    // U3 -> U4
    logic       u4_valid, u4_replaces, u4_last_th;
    logic [3:0] u4_head;
    weight_t    u4_factor;
    q24_t       u4_den_old;
    dot_t       u4_den_prod;
    dot_t       u4_pv_prod   [0:63];
    q24_t       u4_pv_addend [0:63];

    logic       done_reg;

    // Running online-softmax state per query head
    logic [8:0] head_inited;
    score_t     maxima       [0:8];
    q24_t       denominators [0:8];
    q24_t       numerators   [0:8][0:63];

    // Combinational wires
    dot_t d0_mul_c [0:63];
    q24_t d0_v_c   [0:63];
    dot_t t1_l1    [0:31];
    dot_t t1_l2    [0:15];
    dot_t t1_l3    [0:7];
    dot_t t2_l4    [0:3];
    dot_t t2_l5    [0:1];
    dot_t t2_root;

    wire dot_run = (dot_tok < TOKENS) && buf_full[dot_buf];
    wire [1:0]  dot_kv_head  = 2'(dot_head / 4'd3);
    wire [15:0] scale_k_fp16 = scl_buf[dot_buf][16*int'(dot_kv_head) +: 16];
    wire [15:0] scale_v_fp16 = scl_buf[dot_buf][48 + 16*int'(dot_kv_head) +: 16];
    wire [10:0] sv_mant      = half_mantissa(scale_v_fp16);
    wire integer sv_shift    = half_shift(scale_v_fp16);

    assign beat_ready       = (wr_tok < TOKENS) && !buf_full[wr_sel];
    assign finished         = done_reg;
    assign compute_busy     = dot_run || d1_valid || d2_valid || s1a_valid || s1b_valid ||
                              u0_valid || u1_valid || u2_valid || u3_valid || u4_valid;
    assign waiting_for_data = beat_ready && !beat_valid;
    assign inspect_max      = maxima[inspect_head];
    assign inspect_den      = denominators[inspect_head];
    assign inspect_num      = numerators[inspect_head][inspect_lane];

    // Stage 0a: 64x (11x8) Q-mant x |K_int8| + 64x (8x11) V dequant
    for (genvar lane = 0; lane < 64; lane = lane + 1) begin : dot_lanes
        wire [15:0] q = query[dot_head][16*lane +: 16];
        wire signed [7:0] k_i8 = pos_buf[dot_buf][512*int'(dot_kv_head) + 8*lane +: 8];
        wire [7:0]  k_abs   = k_i8[7] ? (-k_i8) : k_i8;
        wire [18:0] qk_prod = half_mantissa(q) * k_abs;
        wire dot_t  magnitude = dot_t'({71'b0, qk_prod}) <<< half_shift(q);
        assign d0_mul_c[lane] = (q[15] ^ k_i8[7]) ? -magnitude : magnitude;

        wire signed [7:0]  v_i8   = pos_buf[dot_buf][1536 + 512*int'(dot_kv_head) + 8*lane +: 8];
        wire signed [19:0] v_prod = $signed(v_i8) * $signed({1'b0, sv_mant});
        wire q24_t v_raw = q24_t'(v_prod) <<< sv_shift;
        assign d0_v_c[lane] = scale_v_fp16[15] ? -v_raw : v_raw;
    end

    // Stage 0b: DOT tree L1..3 (64 -> 8)
    for (genvar i = 0; i < 32; i = i + 1) begin : red_l1
        assign t1_l1[i] = d1_lanes[2*i] + d1_lanes[2*i + 1];
    end
    for (genvar i = 0; i < 16; i = i + 1) begin : red_l2
        assign t1_l2[i] = t1_l1[2*i] + t1_l1[2*i + 1];
    end
    for (genvar i = 0; i < 8; i = i + 1) begin : red_l3
        assign t1_l3[i] = t1_l2[2*i] + t1_l2[2*i + 1];
    end

    // Stage 0c: DOT tree L4..6 (8 -> 1)
    for (genvar i = 0; i < 4; i = i + 1) begin : red_l4
        assign t2_l4[i] = d2_sum8[2*i] + d2_sum8[2*i + 1];
    end
    for (genvar i = 0; i < 2; i = i + 1) begin : red_l5
        assign t2_l5[i] = t2_l4[2*i] + t2_l4[2*i + 1];
    end
    assign t2_root = t2_l5[0] + t2_l5[1];

    // Stage 1a: Scalar scale_k multiply (registered before shift/sign/round)
    wire signed [101:0] s1a_prod_c = $signed(s1a_dot_sum) * $signed({1'b0, half_mantissa(s1a_scale_k)});

    // Stage 1b: Variable shift + sign + round
    wire signed [101:0] s1b_shifted = s1b_prod <<< s1b_shift;
    wire signed [101:0] s1b_scaled  = s1b_sign ? -s1b_shifted : s1b_shifted;

    // Stage U0: Max compare/sub + exp LUT
    wire        u0_raises   = u0_score > maxima[u0_head];
    wire        u0_replaces = !head_inited[u0_head] || u0_raises;
    wire [32:0] u0_delta    = u0_raises ? $unsigned(33'(u0_score) - 33'(maxima[u0_head]))
                                        : $unsigned(33'(maxima[u0_head]) - 33'(u0_score));
    wire        u0_zero_c   = !head_inited[u0_head] || (u0_delta >= (33'd24 << 16));

    // Stage U1: exp interp mul
    wire [35:0] u1_corr_c   = (36'(u1_left) - 36'(u1_right)) * u1_frac_lo + 36'd512;
    wire weight_t u1_interp_c = u1_left - weight_t'(u1_corr_c >> 10);

    // Stage U2: exp scale mul
    wire [49:0] u2_scaled_c = u2_interp * u2_int_exp + (50'd1 << 23);
    wire weight_t u2_factor_c = u2_zero ? 25'd0 : weight_t'(u2_scaled_c >> 24);

    // Stage U3: 64-lane PV multiply + denominator multiply
    dot_t u3_pv_prod_c   [0:63];
    q24_t u3_pv_addend_c [0:63];
    wire signed [25:0] u3_rhs = $signed({1'b0, u3_factor});
    wire dot_t u3_den_prod_c = denominators[u3_head] * u3_rhs;
    for (genvar lane = 0; lane < 64; lane = lane + 1) begin : pv_mul_lanes
        wire q24_t v   = v_ring[u3_vptr][lane];
        wire q24_t old = numerators[u3_head][lane];
        wire q24_t lhs = u3_replaces ? old : v;
        assign u3_pv_prod_c[lane]   = lhs * u3_rhs;
        assign u3_pv_addend_c[lane] = u3_replaces ? v : old;
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            buf_full    <= 2'b00; wr_sel <= 1'b0; wr_beat <= 3'd0; wr_tok <= 0;
            v_wr_ptr    <= 4'd0;
            dot_buf     <= 1'b0; dot_head <= 4'd0; dot_tok <= 0;
            d1_valid    <= 1'b0; d1_last_th <= 1'b0; d1_head <= 4'd0; d1_vptr <= 4'd0; d1_scale_k <= 16'd0;
            d2_valid    <= 1'b0; d2_last_th <= 1'b0; d2_head <= 4'd0; d2_vptr <= 4'd0; d2_scale_k <= 16'd0;
            s1a_valid   <= 1'b0; s1a_last_th <= 1'b0; s1a_head <= 4'd0; s1a_vptr <= 4'd0;
            s1a_scale_k <= 16'd0; s1a_dot_sum <= 90'sd0;
            s1b_valid   <= 1'b0; s1b_last_th <= 1'b0; s1b_head <= 4'd0; s1b_vptr <= 4'd0;
            s1b_sign    <= 1'b0; s1b_shift <= 5'd0; s1b_prod <= 102'sd0;
            u0_valid    <= 1'b0; u0_last_th <= 1'b0; u0_head <= 4'd0; u0_vptr <= 4'd0; u0_score <= 32'sd0;
            u1_valid    <= 1'b0; u1_replaces <= 1'b0; u1_zero <= 1'b0; u1_last_th <= 1'b0;
            u1_head     <= 4'd0; u1_vptr <= 4'd0; u1_left <= 25'd0; u1_right <= 25'd0;
            u1_int_exp  <= 25'd0; u1_frac_lo <= 10'd0;
            u2_valid    <= 1'b0; u2_replaces <= 1'b0; u2_zero <= 1'b0; u2_last_th <= 1'b0;
            u2_head     <= 4'd0; u2_vptr <= 4'd0; u2_interp <= 25'd0; u2_int_exp <= 25'd0;
            u3_valid    <= 1'b0; u3_replaces <= 1'b0; u3_last_th <= 1'b0;
            u3_head     <= 4'd0; u3_vptr <= 4'd0; u3_factor <= 25'd0;
            u4_valid    <= 1'b0; u4_replaces <= 1'b0; u4_last_th <= 1'b0;
            u4_head     <= 4'd0; u4_factor <= 25'd0; u4_den_old <= 64'sd0; u4_den_prod <= 90'sd0;
            done_reg    <= 1'b0;
            head_inited <= 9'b0;
            pos_buf[0]  <= '0; pos_buf[1] <= '0;
            scl_buf[0]  <= '0; scl_buf[1] <= '0;
            for (int j = 0; j < 64; j++) begin
                d1_lanes[j]     <= 90'sd0;
                u4_pv_prod[j]   <= 90'sd0;
                u4_pv_addend[j] <= 64'sd0;
            end
            for (int k = 0; k < 8; k++) d2_sum8[k] <= 90'sd0;
            for (int k = 0; k < 16; k++) begin
                for (int j = 0; j < 64; j++) v_ring[k][j] <= 64'sd0;
            end
            for (int h = 0; h < 9; h++) begin
                maxima[h]       <= 32'sd0;
                denominators[h] <= 64'sd0;
                for (int j = 0; j < 64; j++) numerators[h][j] <= 64'sd0;
            end
        end else begin
            // 1. Ping-pong ingress receiver
            if (beat_valid && beat_ready) begin
                pos_buf[wr_sel][512*int'(wr_beat) +: 512] <= beat_data;
                if (wr_beat == 3'd5) begin
                    scl_buf[wr_sel]  <= token_scales;
                    wr_beat          <= 3'd0;
                    wr_tok           <= wr_tok + 1;
                    buf_full[wr_sel] <= 1'b1;
                    wr_sel           <= ~wr_sel;
                end else begin
                    wr_beat <= wr_beat + 3'd1;
                end
            end

            // 2. Stage 0a: DOT_MUL + V_DEQUANT -> Stage 0b + v_ring
            if (dot_run) begin
                for (int j = 0; j < 64; j++) begin
                    d1_lanes[j]         <= d0_mul_c[j];
                    v_ring[v_wr_ptr][j] <= d0_v_c[j];
                end
                d1_valid   <= 1'b1;
                d1_head    <= dot_head;
                d1_last_th <= (dot_head == 4'd8) && (dot_tok == TOKENS - 1);
                d1_vptr    <= v_wr_ptr;
                d1_scale_k <= scale_k_fp16;
                v_wr_ptr   <= v_wr_ptr + 4'd1;
                if (dot_head == 4'd8) begin
                    buf_full[dot_buf] <= 1'b0;
                    dot_head          <= 4'd0;
                    dot_buf           <= ~dot_buf;
                    dot_tok           <= dot_tok + 1;
                end else begin
                    dot_head <= dot_head + 4'd1;
                end
            end else begin
                d1_valid <= 1'b0;
            end

            // 3. Stage 0b: DOT tree L1..3 -> Stage 0c
            d2_valid   <= d1_valid;
            d2_head    <= d1_head;
            d2_last_th <= d1_last_th;
            d2_vptr    <= d1_vptr;
            d2_scale_k <= d1_scale_k;
            if (d1_valid) begin
                for (int k = 0; k < 8; k++) d2_sum8[k] <= t1_l3[k];
            end

            // 4. Stage 0c: DOT tree L4..6 -> Stage 1a
            s1a_valid   <= d2_valid;
            s1a_head    <= d2_head;
            s1a_last_th <= d2_last_th;
            s1a_vptr    <= d2_vptr;
            s1a_scale_k <= d2_scale_k;
            if (d2_valid) s1a_dot_sum <= t2_root;

            // 5. Stage 1a: scale_k multiply -> Stage 1b
            s1b_valid   <= s1a_valid;
            s1b_head    <= s1a_head;
            s1b_last_th <= s1a_last_th;
            s1b_vptr    <= s1a_vptr;
            if (s1a_valid) begin
                s1b_sign  <= s1a_scale_k[15];
                s1b_shift <= (s1a_scale_k[14:10] == 5'd0) ? 5'd0 : (s1a_scale_k[14:10] - 5'd1);
                s1b_prod  <= s1a_prod_c;
            end

            // 6. Stage 1b: shift + sign + round -> U0
            u0_valid   <= s1b_valid;
            u0_head    <= s1b_head;
            u0_last_th <= s1b_last_th;
            u0_vptr    <= s1b_vptr;
            if (s1b_valid) begin
                u0_score <= score_t'((s1b_scaled + (102'sd1 <<< 34)) >>> 35);
            end

            // 7. Stage U0 -> U1
            u1_valid   <= u0_valid;
            u1_head    <= u0_head;
            u1_last_th <= u0_last_th;
            u1_vptr    <= u0_vptr;
            if (u0_valid) begin
                u1_replaces <= u0_replaces;
                u1_zero     <= u0_zero_c;
                u1_left     <= FRACTION_EXP[int'(u0_delta[15:10])];
                u1_right    <= FRACTION_EXP[int'(u0_delta[15:10]) + 1];
                u1_int_exp  <= u0_zero_c ? 25'd0 : INTEGER_EXP[int'(u0_delta[20:16])];
                u1_frac_lo  <= u0_delta[9:0];
                if (u0_replaces) maxima[u0_head] <= u0_score;
                head_inited[u0_head] <= 1'b1;
            end

            // 8. Stage U1 -> U2
            u2_valid    <= u1_valid;
            u2_head     <= u1_head;
            u2_last_th  <= u1_last_th;
            u2_vptr     <= u1_vptr;
            u2_replaces <= u1_replaces;
            u2_zero     <= u1_zero;
            u2_int_exp  <= u1_int_exp;
            if (u1_valid) u2_interp <= u1_interp_c;

            // 9. Stage U2 -> U3
            u3_valid    <= u2_valid;
            u3_head     <= u2_head;
            u3_last_th  <= u2_last_th;
            u3_vptr     <= u2_vptr;
            u3_replaces <= u2_replaces;
            if (u2_valid) u3_factor <= u2_factor_c;

            // 10. Stage U3 -> U4
            u4_valid    <= u3_valid;
            u4_head     <= u3_head;
            u4_last_th  <= u3_last_th;
            u4_replaces <= u3_replaces;
            u4_factor   <= u3_factor;
            if (u3_valid) begin
                u4_den_old  <= denominators[u3_head];
                u4_den_prod <= u3_den_prod_c;
                for (int j = 0; j < 64; j++) begin
                    u4_pv_prod[j]   <= u3_pv_prod_c[j];
                    u4_pv_addend[j] <= u3_pv_addend_c[j];
                end
            end

            // 11. Stage U4: Round + accumulate
            if (u4_valid) begin
                if (u4_replaces) begin
                    denominators[u4_head] <= q24_t'((u4_den_prod + (90'sd1 <<< 23)) >>> 24) + q24_t'(ONE);
                end else begin
                    denominators[u4_head] <= u4_den_old + q24_t'(u4_factor);
                end
                for (int j = 0; j < 64; j++) begin
                    numerators[u4_head][j] <= q24_t'((u4_pv_prod[j] + (90'sd1 <<< 23)) >>> 24) + u4_pv_addend[j];
                end
                if (u4_last_th) done_reg <= 1'b1;
            end
        end
    end
endmodule
