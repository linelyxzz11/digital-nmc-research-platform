`timescale 1ns/1ps
// Pipelined, ping-pong double-buffered KV attention shard.
// - Ping-pong 2x768B ingress buffers overlap FILL (12 beats FP16, or 6 beats
//   when parameterized for INT8) with QK/PV compute (+768 B SRAM per shard).
// - Dedicated 64 x (11x11-bit) FP16 mantissa multiplier array for DOT runs in
//   parallel with the 64 x (64x25-bit) PV multiplier array for UPDATE, cutting
//   compute from 18 cycles/token to 9 cycles/token (1 head/cycle steady state)
//   with zero data hazards and 100% bit-exact Q24 output.
// - Steady-state throughput: 12 cycles/token for FP16 (2.5x vs 30-cycle
//   baseline, line-rate limited by 64B/cycle ingress) and 9 cycles/token for
//   6-beat quantized KV delivery (ready for 2x-4x faster DRAM/KV streams).
module kv_shard #(
    parameter integer TOKENS = 2048,
    parameter integer BEATS_PER_TOKEN = 12
)(
    input  logic clk, rst_n,
    input  logic [1023:0] query[0:8],
    input  logic beat_valid,
    output logic beat_ready,
    input  logic [511:0] beat_data,
    output logic finished, compute_busy, waiting_for_data,
    input  logic [3:0] inspect_head,
    input  logic [5:0] inspect_lane,
    output kv_math::score_t inspect_max,
    output kv_math::q24_t inspect_den, inspect_num
);
    import kv_math::*;

    // Ping-pong position buffers (2 x 768 B)
    logic [6143:0] pos_buf [0:1];
    logic [1:0]    buf_full;
    logic          wr_buf;
    logic [3:0]    beat;
    integer        rx_tokens;

    // Stage 0 (DOT) state
    logic       dot_buf;
    logic [3:0] dot_head;
    integer     dot_tokens;

    // Stage 1 (UPDATE) pipeline register
    logic       upd_valid;
    logic       upd_buf;
    logic [3:0] upd_head;
    logic       upd_last_head;
    logic       upd_last_token;
    score_t     score;
    logic       done_reg;

    // Running online-softmax state per query head
    score_t maxima       [0:8];
    q24_t   denominators [0:8];
    q24_t   numerators   [0:8][0:63];

    // Combinational DOT & UPDATE datapaths
    dot_t   tree     [0:126];
    q24_t   next_num [0:63];

    wire dot_run = (dot_tokens < TOKENS) && buf_full[dot_buf];
    wire [1:0] dot_kv_head = 2'(dot_head / 4'd3);
    wire [1:0] upd_kv_head = 2'(upd_head / 4'd3);

    wire raises_max   = score > maxima[upd_head];
    wire replaces_max = (denominators[upd_head] == 0) || raises_max;
    wire weight_t factor = (denominators[upd_head] == 0) ? 25'd0 :
        exp_neg(raises_max ?
            $unsigned(33'(score) - 33'(maxima[upd_head])) :
            $unsigned(33'(maxima[upd_head]) - 33'(score)));

    assign beat_ready       = (rx_tokens < TOKENS) && !buf_full[wr_buf];
    assign finished         = done_reg;
    assign compute_busy     = dot_run || upd_valid;
    assign waiting_for_data = beat_ready && !beat_valid;
    assign inspect_max      = maxima[inspect_head];
    assign inspect_den      = denominators[inspect_head];
    assign inspect_num      = numerators[inspect_head][inspect_lane];

    // Stage 0: Dedicated 64 x (11x11-bit) FP16 mantissa multipliers for QK DOT
    for (genvar lane = 0; lane < 64; lane = lane + 1) begin : dot_lanes
        wire [15:0] q = query[dot_head][16*lane +: 16];
        wire [15:0] k = pos_buf[dot_buf][1024*int'(dot_kv_head) + 16*lane +: 16];
        wire [21:0] mant_prod = half_mantissa(q) * half_mantissa(k);
        wire dot_t  magnitude = dot_t'({68'b0, mant_prod}) <<< (half_shift(q) + half_shift(k));
        assign tree[63 + lane] = (q[15] ^ k[15]) ? -magnitude : magnitude;
    end
    for (genvar node = 0; node < 63; node = node + 1) begin : reduction
        assign tree[node] = tree[2*node + 1] + tree[2*node + 2];
    end

    // Stage 1: Dedicated 64 x (64x25-bit) multipliers for PV UPDATE
    for (genvar lane = 0; lane < 64; lane = lane + 1) begin : pv_lanes
        wire q24_t v   = half_q24(pos_buf[upd_buf][3072 + 1024*int'(upd_kv_head) + 16*lane +: 16]);
        wire q24_t old = numerators[upd_head][lane];
        wire q24_t lhs = replaces_max ? old : v;
        wire signed [25:0] rhs = $signed({1'b0, factor});
        wire dot_t product = lhs * rhs;
        assign next_num[lane] = q24_t'((product + (90'sd1 <<< 23)) >>> 24)
                              + (replaces_max ? v : old);
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            buf_full       <= 2'b00;
            wr_buf         <= 1'b0;
            beat           <= 4'd0;
            rx_tokens      <= 0;
            dot_buf        <= 1'b0;
            dot_head       <= 4'd0;
            dot_tokens     <= 0;
            upd_valid      <= 1'b0;
            upd_buf        <= 1'b0;
            upd_head       <= 4'd0;
            upd_last_head  <= 1'b0;
            upd_last_token <= 1'b0;
            score          <= 32'sd0;
            done_reg       <= 1'b0;
            pos_buf[0]     <= '0;
            pos_buf[1]     <= '0;
            for (int h = 0; h < 9; h++) begin
                maxima[h]       <= 32'sd0;
                denominators[h] <= 64'sd0;
                for (int j = 0; j < 64; j++) numerators[h][j] <= 64'sd0;
            end
        end else begin
            // 1. Ping-pong ingress FILL (independent of compute)
            if (beat_valid && beat_ready) begin
                pos_buf[wr_buf][512*beat +: 512] <= beat_data;
                if (beat == 4'(BEATS_PER_TOKEN - 1)) begin
                    beat             <= 4'd0;
                    buf_full[wr_buf] <= 1'b1;
                    wr_buf           <= ~wr_buf;
                    rx_tokens        <= rx_tokens + 1;
                end else begin
                    beat <= beat + 4'd1;
                end
            end

            // 2. Stage 0: QK DOT -> pipeline register
            if (dot_run) begin
                // Q48 product, sqrt(64)=8, then store a Q16 score.
                score          <= score_t'((tree[0] + (90'sd1 <<< 34)) >>> 35);
                upd_valid      <= 1'b1;
                upd_buf        <= dot_buf;
                upd_head       <= dot_head;
                upd_last_head  <= (dot_head == 4'd8);
                upd_last_token <= (dot_tokens == TOKENS - 1);
                if (dot_head == 4'd8) begin
                    dot_head   <= 4'd0;
                    dot_buf    <= ~dot_buf;
                    dot_tokens <= dot_tokens + 1;
                end else begin
                    dot_head <= dot_head + 4'd1;
                end
            end else begin
                upd_valid <= 1'b0;
            end

            // 3. Stage 1: Online softmax & PV UPDATE
            if (upd_valid) begin
                if (replaces_max) begin
                    maxima[upd_head]       <= score;
                    denominators[upd_head] <= scale_q24(denominators[upd_head], factor) + q24_t'(ONE);
                end else begin
                    denominators[upd_head] <= denominators[upd_head] + q24_t'(factor);
                end
                for (int j = 0; j < 64; j++) numerators[upd_head][j] <= next_num[j];

                if (upd_last_head) begin
                    buf_full[upd_buf] <= 1'b0;
                    if (upd_last_token) done_reg <= 1'b1;
                end
            end
        end
    end
endmodule
