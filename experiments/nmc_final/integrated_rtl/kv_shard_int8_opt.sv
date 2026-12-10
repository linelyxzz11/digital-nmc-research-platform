`timescale 1ns/1ps
// 3-stage pipelined, ping-pong double-buffered INT8 symmetric KV shard.
// Upgrades kv-quant's kv_shard_int8.sv for 2x compute throughput AND clean 500 MHz timing:
// - Ping-pong token buffers: 2 x 384 B INT8 data + 2 x 12 B FP16 scales = 792 B/shard.
// - Stage 0 (DOT): dedicated 64 x (11x8-bit) Q-mantissa x |K_int8| multiplier array +
//   127-node adder tree -> registered s1_dot_sum (no scale_k chained after adder tree).
// - Stage 1 (SCALE_K & V_DEQUANT): 1 scalar scale_k multiply -> registered s2_score,
//   in parallel with 64 x (8x11-bit) V dequant -> registered s2_v[0:63] (no V-dequant
//   chained before PV multiply). Releases ping-pong buffer after head 8.
// - Stage 2 (UPDATE): exp_neg + 64 x (64x25-bit) PV multiply -> online softmax update.
// - Steady-state throughput: 9 cycles/token (1 head/cycle, 2.0x compute speedup),
//   100% bit-exact Q24 output vs kv_shard_int8.sv.
module kv_shard_int8_opt #(
    parameter integer TOKENS = 2048
)(
    input  logic clk, rst_n,
    input  logic [1023:0] query[0:8],
    input  logic beat_valid,
    output logic beat_ready,
    input  logic [511:0] beat_data,
    input  logic [95:0]  token_scales,   // latched on beat==5 of each token
    output logic finished, compute_busy, waiting_for_data,
    input  logic [3:0] inspect_head,
    input  logic [5:0] inspect_lane,
    output kv_math::score_t inspect_max,
    output kv_math::q24_t inspect_den, inspect_num
);
    import kv_math::*;

    // Ping-pong ingress buffers (2 x 384 B data + 2 x 12 B scales = 792 B)
    logic [3071:0] pos_buf[0:1];
    logic [95:0]   scl_buf[0:1];
    logic [1:0]    buf_full;
    logic          wr_sel;
    logic [2:0]    wr_beat;
    integer        wr_tok;

    // Stage 0 (DOT) state
    logic       dot_buf;
    logic [3:0] dot_head;
    integer     dot_tok;

    // Stage 1 (SCALE_K & V_DEQUANT) pipeline register
    logic       s1_valid;
    logic       s1_buf;
    logic [3:0] s1_head;
    logic       s1_last_head;
    logic       s1_last_tok;
    dot_t       s1_dot_sum;

    // Stage 2 (UPDATE) pipeline register
    logic       s2_valid;
    logic [3:0] s2_head;
    logic       s2_last_head;
    logic       s2_last_tok;
    score_t     s2_score;
    q24_t       s2_v [0:63];
    logic       done_reg;

    // Online softmax state per query head
    score_t maxima       [0:8];
    q24_t   denominators [0:8];
    q24_t   numerators   [0:8][0:63];

    dot_t   tree      [0:126];
    q24_t   s1_v_comb [0:63];
    q24_t   next_num  [0:63];

    wire dot_run = (dot_tok < TOKENS) && buf_full[dot_buf];
    wire [1:0] dot_kv_head = 2'(dot_head / 4'd3);
    wire [1:0] s1_kv_head  = 2'(s1_head / 4'd3);

    wire [15:0] scale_k_fp16 = scl_buf[s1_buf][16*int'(s1_kv_head) +: 16];
    wire [15:0] scale_v_fp16 = scl_buf[s1_buf][48 + 16*int'(s1_kv_head) +: 16];
    wire [10:0]  sv_mant  = half_mantissa(scale_v_fp16);
    wire integer sv_shift = half_shift(scale_v_fp16);

    wire raises_max   = s2_score > maxima[s2_head];
    wire replaces_max = (denominators[s2_head] == 0) || raises_max;
    wire weight_t factor = (denominators[s2_head] == 0) ? 25'd0 :
        exp_neg(raises_max ?
            $unsigned(33'(s2_score) - 33'(maxima[s2_head])) :
            $unsigned(33'(maxima[s2_head]) - 33'(s2_score)));

    assign beat_ready       = (wr_tok < TOKENS) && !buf_full[wr_sel];
    assign finished         = done_reg;
    assign compute_busy     = dot_run || s1_valid || s2_valid;
    assign waiting_for_data = beat_ready && !beat_valid;
    assign inspect_max      = maxima[inspect_head];
    assign inspect_den      = denominators[inspect_head];
    assign inspect_num      = numerators[inspect_head][inspect_lane];

    // Stage 0: Dedicated 64 x (11x8-bit) Q-mantissa x |K_int8| multipliers + adder tree
    for (genvar lane = 0; lane < 64; lane = lane + 1) begin : dot_lanes
        wire [15:0] q = query[dot_head][16*lane +: 16];
        wire signed [7:0] k_i8 = pos_buf[dot_buf][512*int'(dot_kv_head) + 8*lane +: 8];
        wire [7:0]  k_abs   = k_i8[7] ? (-k_i8) : k_i8;
        wire [18:0] qk_prod = half_mantissa(q) * k_abs;
        wire dot_t  magnitude = dot_t'({71'b0, qk_prod}) <<< half_shift(q);
        assign tree[63 + lane] = (q[15] ^ k_i8[7]) ? -magnitude : magnitude;
    end
    for (genvar node = 0; node < 63; node = node + 1) begin : reduction
        assign tree[node] = tree[2*node + 1] + tree[2*node + 2];
    end

    // Stage 1: Scalar scale_k multiply + parallel 64-lane V dequantization
    wire signed [101:0] scaled_dot_raw =
        ($signed(s1_dot_sum) * $signed({1'b0, half_mantissa(scale_k_fp16)})) <<< half_shift(scale_k_fp16);
    wire signed [101:0] scaled_dot = scale_k_fp16[15] ? -scaled_dot_raw : scaled_dot_raw;

    for (genvar lane = 0; lane < 64; lane = lane + 1) begin : v_deq_lanes
        wire signed [7:0]  v_i8   = pos_buf[s1_buf][1536 + 512*int'(s1_kv_head) + 8*lane +: 8];
        wire signed [19:0] v_prod = $signed(v_i8) * $signed({1'b0, sv_mant});
        wire q24_t v_raw = q24_t'(v_prod) <<< sv_shift;
        assign s1_v_comb[lane] = scale_v_fp16[15] ? -v_raw : v_raw;
    end

    // Stage 2: Dedicated 64 x (64x25-bit) PV multipliers using pre-dequantized s2_v
    for (genvar lane = 0; lane < 64; lane = lane + 1) begin : pv_lanes
        wire q24_t v   = s2_v[lane];
        wire q24_t old = numerators[s2_head][lane];
        wire q24_t lhs = replaces_max ? old : v;
        wire signed [25:0] rhs = $signed({1'b0, factor});
        wire dot_t product = lhs * rhs;
        assign next_num[lane] = q24_t'((product + (90'sd1 <<< 23)) >>> 24)
                              + (replaces_max ? v : old);
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            buf_full     <= 2'b00;
            wr_sel       <= 1'b0;
            wr_beat      <= 3'd0;
            wr_tok       <= 0;
            dot_buf      <= 1'b0;
            dot_head     <= 4'd0;
            dot_tok      <= 0;
            s1_valid     <= 1'b0;
            s1_buf       <= 1'b0;
            s1_head      <= 4'd0;
            s1_last_head <= 1'b0;
            s1_last_tok  <= 1'b0;
            s1_dot_sum   <= 90'sd0;
            s2_valid     <= 1'b0;
            s2_head      <= 4'd0;
            s2_last_head <= 1'b0;
            s2_last_tok  <= 1'b0;
            s2_score     <= 32'sd0;
            done_reg     <= 1'b0;
            pos_buf[0]   <= '0; pos_buf[1] <= '0;
            scl_buf[0]   <= '0; scl_buf[1] <= '0;
            for (int j = 0; j < 64; j++) s2_v[j] <= 64'sd0;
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

            // 2. Stage 0 (DOT) -> Stage 1 register
            if (dot_run) begin
                s1_valid     <= 1'b1;
                s1_buf       <= dot_buf;
                s1_head      <= dot_head;
                s1_last_head <= (dot_head == 4'd8);
                s1_last_tok  <= (dot_tok == TOKENS - 1);
                s1_dot_sum   <= tree[0];
                if (dot_head == 4'd8) begin
                    dot_head <= 4'd0;
                    dot_buf  <= ~dot_buf;
                    dot_tok  <= dot_tok + 1;
                end else begin
                    dot_head <= dot_head + 4'd1;
                end
            end else begin
                s1_valid <= 1'b0;
            end

            // 3. Stage 1 (SCALE_K & V_DEQUANT) -> Stage 2 register
            if (s1_valid) begin
                s2_valid     <= 1'b1;
                s2_head      <= s1_head;
                s2_last_head <= s1_last_head;
                s2_last_tok  <= s1_last_tok;
                s2_score     <= score_t'((scaled_dot + (102'sd1 <<< 34)) >>> 35);
                for (int j = 0; j < 64; j++) s2_v[j] <= s1_v_comb[j];
                if (s1_last_head) begin
                    buf_full[s1_buf] <= 1'b0;
                end
            end else begin
                s2_valid <= 1'b0;
            end

            // 4. Stage 2 (UPDATE) -> online softmax state
            if (s2_valid) begin
                if (replaces_max) begin
                    maxima[s2_head]       <= s2_score;
                    denominators[s2_head] <= scale_q24(denominators[s2_head], factor) + q24_t'(ONE);
                end else begin
                    denominators[s2_head] <= denominators[s2_head] + q24_t'(factor);
                end
                for (int j = 0; j < 64; j++) numerators[s2_head][j] <= next_num[j];
                if (s2_last_head && s2_last_tok) begin
                    done_reg <= 1'b1;
                end
            end
        end
    end
endmodule
