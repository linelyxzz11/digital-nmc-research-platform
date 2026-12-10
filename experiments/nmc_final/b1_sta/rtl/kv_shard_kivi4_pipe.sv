`timescale 1ns/1ps
// B1 Timing-Closed Pipelined KIVI-INT4 KV Attention Shard (drop-in replacement for kv_shard_kivi4).
// Breaks every single-cycle timing bottleneck flagged in Codex Review B1:
// - Stage 0 (DEQUANT): 64x (4b x 11b) K & V dequant -> k_q24_d[0:63], v_ring[wr_ptr].
// - Stage 1a (DOT_MUL): 64x (64b x 11b) Q*K mul + shift + sign -> d1_lanes[0:63].
// - Stage 1b (DOT_T13): 3-level 90-bit adder tree (64 -> 8) -> d2_sum8[0:7].
// - Stage 1c (DOT_T46): 3-level 90-bit adder tree (8 -> 1) + round -> u0_score.
// - Stage 2a (U0): Max compare/sub + head_inited/maxima update + exp LUT lookup.
// - Stage 2b (U1): exp_neg interpolation multiply (1st DSP).
// - Stage 2c (U2): exp_neg integer scale multiply (2nd DSP) -> u3_factor.
// - Stage 2d (U3): 64x (64b x 25b) PV multiply + denominator multiply (3rd DSP).
// - Stage 2e (U4): Round + accumulate into numerators/denominators.
// Because the 9 query heads interleave round-robin (revisit distance = 9 cycles > 2-cycle U3->U4
// writeback), this 9-stage pipeline maintains II=1 (9 cycles/token) with ZERO stalls and
// 100% bit-exact Q24 output (+6 cycles total drain latency across 2,048 tokens).
module kv_shard_kivi4 #(
    parameter integer TOKENS      = 2048,
    parameter integer SINK_TOKENS = 0
)(
    input  logic clk, rst_n,
    input  logic [1023:0] query[0:8],
    input  logic beat_valid,
    output logic beat_ready,
    input  logic [511:0]  beat_data,
    input  logic [191:0]  v_meta,
    input  logic          is_fp16_sink,
    input  logic [6143:0] sink_kv_fp16,
    input  logic [3071:0] k_tile_scale,
    input  logic [3071:0] k_tile_zp,
    output integer        dot_tok_idx,
    output logic finished, compute_busy, waiting_for_data,
    input  logic [3:0] inspect_head,
    input  logic [5:0] inspect_lane,
    output kv_math::score_t inspect_max,
    output kv_math::q24_t inspect_den, inspect_num
);
    import kv_math::*;

    // Ping-pong ingress buffers
    logic [1535:0] pos_buf   [0:1];
    logic [191:0]  vmeta_buf [0:1];
    logic          sink_buf  [0:1];
    logic [6143:0] fp16_buf  [0:1];
    logic [1:0]    buf_full;
    logic          wr_buf;
    logic [1:0]    beat;
    integer        rx_tokens;

    // 8-entry circular buffer for in-flight V vectors (covers 6-cycle D0->U3 latency)
    q24_t       v_ring [0:7][0:63];
    logic [2:0] v_wr_ptr;

    // Stage 0 (DEQUANT) state
    logic       deq_buf;
    logic [3:0] deq_head;
    integer     deq_tokens;

    // Stage 0 -> Stage 1a (DOT_MUL)
    logic       d0_valid;
    logic [3:0] d0_head;
    logic       d0_last_th;
    logic [2:0] d0_vptr;
    q24_t       k_q24_d [0:63];

    // Stage 1a -> Stage 1b (DOT_T13)
    logic       d1_valid;
    logic [3:0] d1_head;
    logic       d1_last_th;
    logic [2:0] d1_vptr;
    dot_t       d1_lanes [0:63];

    // Stage 1b -> Stage 1c (DOT_T46)
    logic       d2_valid;
    logic [3:0] d2_head;
    logic       d2_last_th;
    logic [2:0] d2_vptr;
    dot_t       d2_sum8 [0:7];

    // Stage 1c -> Stage 2a (U0: max cmp/sub & exp LUT)
    logic       u0_valid;
    logic [3:0] u0_head;
    logic       u0_last_th;
    logic [2:0] u0_vptr;
    score_t     u0_score;

    // Stage 2a -> Stage 2b (U1: exp interp mul)
    logic       u1_valid, u1_replaces, u1_zero, u1_last_th;
    logic [3:0] u1_head;
    logic [2:0] u1_vptr;
    weight_t    u1_left, u1_right, u1_int_exp;
    logic [9:0] u1_frac_lo;

    // Stage 2b -> Stage 2c (U2: exp scale mul)
    logic       u2_valid, u2_replaces, u2_zero, u2_last_th;
    logic [3:0] u2_head;
    logic [2:0] u2_vptr;
    weight_t    u2_interp, u2_int_exp;

    // Stage 2c -> Stage 2d (U3: PV mul + den mul)
    logic       u3_valid, u3_replaces, u3_last_th;
    logic [3:0] u3_head;
    logic [2:0] u3_vptr;
    weight_t    u3_factor;

    // Stage 2d -> Stage 2e (U4: round + accumulate)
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

    // Combinational stage wires
    q24_t k_deq_c  [0:63];
    q24_t v_deq_c  [0:63];
    dot_t d0_mul_c [0:63];
    dot_t t1_l1    [0:31];
    dot_t t1_l2    [0:15];
    dot_t t1_l3    [0:7];
    dot_t t2_l4    [0:3];
    dot_t t2_l5    [0:1];
    dot_t t2_root;

    wire deq_run = (deq_tokens < TOKENS) && buf_full[deq_buf];
    wire [1:0] deq_kv_head = 2'(deq_head / 4'd3);

    assign dot_tok_idx      = deq_tokens;
    assign beat_ready       = (rx_tokens < TOKENS) && !buf_full[wr_buf];
    assign finished         = done_reg;
    assign compute_busy     = deq_run || d0_valid || d1_valid || d2_valid ||
                              u0_valid || u1_valid || u2_valid || u3_valid || u4_valid;
    assign waiting_for_data = beat_ready && !beat_valid;
    assign inspect_max      = maxima[inspect_head];
    assign inspect_den      = denominators[inspect_head];
    assign inspect_num      = numerators[inspect_head][inspect_lane];

    function automatic q24_t dequant_u4_q24(
        input logic [3:0]  u4,
        input logic [15:0] sc_fp16,
        input logic [15:0] zp_fp16
    );
        logic [14:0] scaled_mant;
        q24_t term, zp_q24;
        scaled_mant = {11'b0, u4} * {4'b0, half_mantissa(sc_fp16)};
        term = q24_t'({49'b0, scaled_mant}) <<< half_shift(sc_fp16);
        if (sc_fp16[15]) term = -term;
        zp_q24 = half_q24(zp_fp16);
        return term + zp_q24;
    endfunction

    // Stage 0: DEQUANT
    for (genvar lane = 0; lane < 64; lane = lane + 1) begin : deq_lanes
        localparam int GRP = lane / 32;
        wire [3:0]  k_u4 = pos_buf[deq_buf][256*int'(deq_kv_head) + 4*lane +: 4];
        wire [15:0] k_sc = k_tile_scale[1024*int'(deq_kv_head) + 16*lane +: 16];
        wire [15:0] k_zp = k_tile_zp[1024*int'(deq_kv_head) + 16*lane +: 16];
        wire [15:0] k_fp = fp16_buf[deq_buf][1024*int'(deq_kv_head) + 16*lane +: 16];
        assign k_deq_c[lane] = sink_buf[deq_buf] ? half_q24(k_fp) : dequant_u4_q24(k_u4, k_sc, k_zp);

        wire [3:0]  v_u4 = pos_buf[deq_buf][768 + 256*int'(deq_kv_head) + 4*lane +: 4];
        wire [15:0] v_sc = vmeta_buf[deq_buf][16*(2*int'(deq_kv_head) + GRP) +: 16];
        wire [15:0] v_zp = vmeta_buf[deq_buf][96 + 16*(2*int'(deq_kv_head) + GRP) +: 16];
        wire [15:0] v_fp = fp16_buf[deq_buf][3072 + 1024*int'(deq_kv_head) + 16*lane +: 16];
        assign v_deq_c[lane] = sink_buf[deq_buf] ? half_q24(v_fp) : dequant_u4_q24(v_u4, v_sc, v_zp);
    end

    // Stage 1a: DOT_MUL (64 lanes)
    for (genvar lane = 0; lane < 64; lane = lane + 1) begin : dot_lanes
        wire [15:0] q = query[d0_head][16*lane +: 16];
        wire dot_t prod_raw = $signed(k_q24_d[lane]) * $signed({1'b0, half_mantissa(q)});
        wire dot_t prod_sh  = prod_raw <<< half_shift(q);
        assign d0_mul_c[lane] = q[15] ? -prod_sh : prod_sh;
    end

    // Stage 1b: DOT adder tree levels 1..3 (64 -> 8)
    for (genvar i = 0; i < 32; i = i + 1) begin : red_l1
        assign t1_l1[i] = d1_lanes[2*i] + d1_lanes[2*i + 1];
    end
    for (genvar i = 0; i < 16; i = i + 1) begin : red_l2
        assign t1_l2[i] = t1_l1[2*i] + t1_l1[2*i + 1];
    end
    for (genvar i = 0; i < 8; i = i + 1) begin : red_l3
        assign t1_l3[i] = t1_l2[2*i] + t1_l2[2*i + 1];
    end

    // Stage 1c: DOT adder tree levels 4..6 (8 -> 1)
    for (genvar i = 0; i < 4; i = i + 1) begin : red_l4
        assign t2_l4[i] = d2_sum8[2*i] + d2_sum8[2*i + 1];
    end
    for (genvar i = 0; i < 2; i = i + 1) begin : red_l5
        assign t2_l5[i] = t2_l4[2*i] + t2_l4[2*i + 1];
    end
    assign t2_root = t2_l5[0] + t2_l5[1];

    // Stage 2a (U0): Max compare/sub + exp LUT
    wire        u0_raises   = u0_score > maxima[u0_head];
    wire        u0_replaces = !head_inited[u0_head] || u0_raises;
    wire [32:0] u0_delta    = u0_raises ? $unsigned(33'(u0_score) - 33'(maxima[u0_head]))
                                        : $unsigned(33'(maxima[u0_head]) - 33'(u0_score));
    wire        u0_zero_c   = !head_inited[u0_head] || (u0_delta >= (33'd24 << 16));

    // Stage 2b (U1): exp interp multiply
    wire [35:0] u1_corr_c   = (36'(u1_left) - 36'(u1_right)) * u1_frac_lo + 36'd512;
    wire weight_t u1_interp_c = u1_left - weight_t'(u1_corr_c >> 10);

    // Stage 2c (U2): exp integer scale multiply
    wire [49:0] u2_scaled_c = u2_interp * u2_int_exp + (50'd1 << 23);
    wire weight_t u2_factor_c = u2_zero ? 25'd0 : weight_t'(u2_scaled_c >> 24);

    // Stage 2d (U3): 64-lane PV multiply + denominator multiply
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
            buf_full    <= 2'b00; wr_buf <= 1'b0; beat <= 2'd0; rx_tokens <= 0;
            v_wr_ptr    <= 3'd0;
            deq_buf     <= 1'b0; deq_head <= 4'd0; deq_tokens <= 0;
            d0_valid    <= 1'b0; d0_head <= 4'd0; d0_last_th <= 1'b0; d0_vptr <= 3'd0;
            d1_valid    <= 1'b0; d1_head <= 4'd0; d1_last_th <= 1'b0; d1_vptr <= 3'd0;
            d2_valid    <= 1'b0; d2_head <= 4'd0; d2_last_th <= 1'b0; d2_vptr <= 3'd0;
            u0_valid    <= 1'b0; u0_head <= 4'd0; u0_last_th <= 1'b0; u0_vptr <= 3'd0; u0_score <= 32'sd0;
            u1_valid    <= 1'b0; u1_replaces <= 1'b0; u1_zero <= 1'b0; u1_last_th <= 1'b0;
            u1_head     <= 4'd0; u1_vptr <= 3'd0; u1_left <= 25'd0; u1_right <= 25'd0;
            u1_int_exp  <= 25'd0; u1_frac_lo <= 10'd0;
            u2_valid    <= 1'b0; u2_replaces <= 1'b0; u2_zero <= 1'b0; u2_last_th <= 1'b0;
            u2_head     <= 4'd0; u2_vptr <= 3'd0; u2_interp <= 25'd0; u2_int_exp <= 25'd0;
            u3_valid    <= 1'b0; u3_replaces <= 1'b0; u3_last_th <= 1'b0;
            u3_head     <= 4'd0; u3_vptr <= 3'd0; u3_factor <= 25'd0;
            u4_valid    <= 1'b0; u4_replaces <= 1'b0; u4_last_th <= 1'b0;
            u4_head     <= 4'd0; u4_factor <= 25'd0; u4_den_old <= 64'sd0; u4_den_prod <= 90'sd0;
            done_reg    <= 1'b0;
            head_inited <= 9'b0;
            pos_buf[0]  <= '0; pos_buf[1]   <= '0;
            vmeta_buf[0]<= '0; vmeta_buf[1] <= '0;
            sink_buf[0] <= 1'b0; sink_buf[1]<= 1'b0;
            fp16_buf[0] <= '0; fp16_buf[1]  <= '0;
            for (int j = 0; j < 64; j++) begin
                k_q24_d[j]      <= 64'sd0;
                d1_lanes[j]     <= 90'sd0;
                u4_pv_prod[j]   <= 90'sd0;
                u4_pv_addend[j] <= 64'sd0;
            end
            for (int k = 0; k < 8; k++) begin
                d2_sum8[k] <= 90'sd0;
                for (int j = 0; j < 64; j++) v_ring[k][j] <= 64'sd0;
            end
            for (int h = 0; h < 9; h++) begin
                maxima[h]       <= 32'sd0;
                denominators[h] <= 64'sd0;
                for (int j = 0; j < 64; j++) numerators[h][j] <= 64'sd0;
            end
        end else begin
            // 1. Ping-pong ingress FILL (3 beats/token)
            if (beat_valid && beat_ready) begin
                pos_buf[wr_buf][512*int'(beat) +: 512] <= beat_data;
                if (beat == 2'd2) begin
                    vmeta_buf[wr_buf] <= v_meta;
                    sink_buf[wr_buf]  <= is_fp16_sink;
                    if (is_fp16_sink) fp16_buf[wr_buf] <= sink_kv_fp16;
                    beat             <= 2'd0;
                    buf_full[wr_buf] <= 1'b1;
                    wr_buf           <= ~wr_buf;
                    rx_tokens        <= rx_tokens + 1;
                end else begin
                    beat <= beat + 2'd1;
                end
            end

            // 2. Stage 0: DEQUANT -> Stage 1a + v_ring
            if (deq_run) begin
                for (int j = 0; j < 64; j++) begin
                    k_q24_d[j]          <= k_deq_c[j];
                    v_ring[v_wr_ptr][j] <= v_deq_c[j];
                end
                d0_valid   <= 1'b1;
                d0_head    <= deq_head;
                d0_last_th <= (deq_head == 4'd8) && (deq_tokens == TOKENS - 1);
                d0_vptr    <= v_wr_ptr;
                v_wr_ptr   <= v_wr_ptr + 3'd1;
                if (deq_head == 4'd8) begin
                    buf_full[deq_buf] <= 1'b0;
                    deq_head          <= 4'd0;
                    deq_buf           <= ~deq_buf;
                    deq_tokens        <= deq_tokens + 1;
                end else begin
                    deq_head <= deq_head + 4'd1;
                end
            end else begin
                d0_valid <= 1'b0;
            end

            // 3. Stage 1a: DOT_MUL -> Stage 1b
            d1_valid   <= d0_valid;
            d1_head    <= d0_head;
            d1_last_th <= d0_last_th;
            d1_vptr    <= d0_vptr;
            if (d0_valid) begin
                for (int j = 0; j < 64; j++) d1_lanes[j] <= d0_mul_c[j];
            end

            // 4. Stage 1b: DOT adder tree L1..3 -> Stage 1c
            d2_valid   <= d1_valid;
            d2_head    <= d1_head;
            d2_last_th <= d1_last_th;
            d2_vptr    <= d1_vptr;
            if (d1_valid) begin
                for (int k = 0; k < 8; k++) d2_sum8[k] <= t1_l3[k];
            end

            // 5. Stage 1c: DOT adder tree L4..6 + round -> Stage 2a (U0)
            u0_valid   <= d2_valid;
            u0_head    <= d2_head;
            u0_last_th <= d2_last_th;
            u0_vptr    <= d2_vptr;
            if (d2_valid) begin
                u0_score <= score_t'((t2_root + (90'sd1 <<< 34)) >>> 35);
            end

            // 6. Stage 2a (U0): Max compare/sub + exp LUT -> U1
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

            // 7. Stage 2b (U1): exp interp mul -> U2
            u2_valid    <= u1_valid;
            u2_head     <= u1_head;
            u2_last_th  <= u1_last_th;
            u2_vptr     <= u1_vptr;
            u2_replaces <= u1_replaces;
            u2_zero     <= u1_zero;
            u2_int_exp  <= u1_int_exp;
            if (u1_valid) u2_interp <= u1_interp_c;

            // 8. Stage 2c (U2): exp scale mul -> U3
            u3_valid    <= u2_valid;
            u3_head     <= u2_head;
            u3_last_th  <= u2_last_th;
            u3_vptr     <= u2_vptr;
            u3_replaces <= u2_replaces;
            if (u2_valid) u3_factor <= u2_factor_c;

            // 9. Stage 2d (U3): PV multiply + den multiply -> U4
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

            // 10. Stage 2e (U4): Round + accumulate into softmax state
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
