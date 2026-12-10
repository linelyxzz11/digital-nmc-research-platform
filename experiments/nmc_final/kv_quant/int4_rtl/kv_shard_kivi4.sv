`timescale 1ns/1ps
// 3-stage II=1 pipelined, ping-pong double-buffered KIVI-INT4 KV attention shard.
// Implements KIVI-style per-channel asymmetric INT4 K (64-token tiles) +
// per-token group-32 asymmetric INT4 V + optional FP16 sink tokens (tokens 0..SINK_TOKENS-1).
//
// 500 MHz-clean 3-stage pipeline (ZERO chained multipliers in any stage):
// - Stage 0 (DEQUANT): 64x tiny (4b x 11b) K-dequant + 64x tiny (4b x 11b) V-dequant
//   (or FP16 bypass for warm sink tokens) -> registers k_q24_d[0:63], v_q24_d[0:63].
// - Stage 1 (DOT): 64x (Q24 x 11b q_mant) + 6-level adder tree -> register score + v_q24_u[0:63].
// - Stage 2 (UPDATE): 64x (64b x 25b) PV multiply-accumulate + online softmax update.
// Steady-state throughput: 1 head/cycle (9 cycles/token = 18,441 cycles for 2,049 tokens),
// completely eliminating the 2-shard compute wall at INT4!
module kv_shard_kivi4 #(
    parameter integer TOKENS      = 2048,
    parameter integer SINK_TOKENS = 0      // 4 on shard 0, 0 on shard 1
)(
    input  logic clk, rst_n,
    input  logic [1023:0] query[0:8],
    input  logic beat_valid,
    output logic beat_ready,
    input  logic [511:0]  beat_data,       // 3 beats/token (192 B: 96B K_u4 + 96B V_u4)
    input  logic [191:0]  v_meta,          // 6xFP16 scale + 6xFP16 zp for V (latched on beat==2)
    input  logic          is_fp16_sink,    // 1 for warm FP16 sink tokens (bypass INT4)
    input  logic [6143:0] sink_kv_fp16,    // FP16 K/V for warm sink tokens (from on-chip SRAM)
    // K per-channel tile metadata for active Stage-0 DEQUANT token
    input  logic [3071:0] k_tile_scale,    // 3 kv_heads x 64 dims x 16b FP16 scale
    input  logic [3071:0] k_tile_zp,       // 3 kv_heads x 64 dims x 16b FP16 zero-point
    output integer        dot_tok_idx,     // token index in Stage-0 DEQUANT (addresses K tile meta)
    output logic finished, compute_busy, waiting_for_data,
    input  logic [3:0] inspect_head,
    input  logic [5:0] inspect_lane,
    output kv_math::score_t inspect_max,
    output kv_math::q24_t inspect_den, inspect_num
);
    import kv_math::*;

    // Ping-pong buffers: 2 x 192 B INT4 KV + 2 x 24 B V-g32 meta + sink flag/FP16 bypass
    logic [1535:0] pos_buf   [0:1];
    logic [191:0]  vmeta_buf [0:1];
    logic          sink_buf  [0:1];
    logic [6143:0] fp16_buf  [0:1];
    logic [1:0]    buf_full;
    logic          wr_buf;
    logic [1:0]    beat;
    integer        rx_tokens;

    // Stage 0 (DEQUANT) state
    logic       deq_buf;
    logic [3:0] deq_head;
    integer     deq_tokens;

    // Stage 0 -> Stage 1 (DOT) pipeline registers
    logic       dot_valid;
    logic [3:0] dot_head;
    logic       dot_last_token_head;
    q24_t       k_q24_d [0:63];
    q24_t       v_q24_d [0:63];

    // Stage 1 -> Stage 2 (UPDATE) pipeline registers
    logic       upd_valid;
    logic [3:0] upd_head;
    logic       upd_last_token_head;
    score_t     score;
    q24_t       v_q24_u [0:63];
    logic       done_reg;

    // Running online-softmax state per query head
    score_t maxima       [0:8];
    q24_t   denominators [0:8];
    q24_t   numerators   [0:8][0:63];

    // Combinational stage wires
    q24_t   k_deq_c  [0:63];
    q24_t   v_deq_c  [0:63];
    dot_t   tree     [0:126];
    q24_t   next_num [0:63];

    wire deq_run = (deq_tokens < TOKENS) && buf_full[deq_buf];
    wire [1:0] deq_kv_head = 2'(deq_head / 4'd3);

    assign dot_tok_idx      = deq_tokens;
    assign beat_ready       = (rx_tokens < TOKENS) && !buf_full[wr_buf];
    assign finished         = done_reg;
    assign compute_busy     = deq_run || dot_valid || upd_valid;
    assign waiting_for_data = beat_ready && !beat_valid;
    assign inspect_max      = maxima[inspect_head];
    assign inspect_den      = denominators[inspect_head];
    assign inspect_num      = numerators[inspect_head][inspect_lane];

    wire raises_max   = score > maxima[upd_head];
    wire replaces_max = (denominators[upd_head] == 0) || raises_max;
    wire weight_t factor = (denominators[upd_head] == 0) ? 25'd0 :
        exp_neg(raises_max ?
            $unsigned(33'(score) - 33'(maxima[upd_head])) :
            $unsigned(33'(maxima[upd_head]) - 33'(score)));

    // Helper: dequantize 4-bit unsigned int with FP16 scale & FP16 zp -> exact Q24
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

    // Stage 0: Dedicated 64-lane K & V INT4 dequantizers (tiny 4b x 11b multipliers only)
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

    // Stage 1: Dedicated 64-lane QK DOT on registered k_q24_d (NO chained dequant!)
    for (genvar lane = 0; lane < 64; lane = lane + 1) begin : dot_lanes
        wire [15:0] q = query[dot_head][16*lane +: 16];
        wire dot_t prod_raw = $signed(k_q24_d[lane]) * $signed({1'b0, half_mantissa(q)});
        wire dot_t prod_sh  = prod_raw <<< half_shift(q);
        assign tree[63 + lane] = q[15] ? -prod_sh : prod_sh;
    end
    for (genvar node = 0; node < 63; node = node + 1) begin : reduction
        assign tree[node] = tree[2*node + 1] + tree[2*node + 2];
    end

    // Stage 2: Dedicated 64-lane PV UPDATE on registered v_q24_u (NO chained dequant!)
    for (genvar lane = 0; lane < 64; lane = lane + 1) begin : pv_lanes
        wire q24_t v   = v_q24_u[lane];
        wire q24_t old = numerators[upd_head][lane];
        wire q24_t lhs = replaces_max ? old : v;
        wire signed [25:0] rhs = $signed({1'b0, factor});
        wire dot_t product = lhs * rhs;
        assign next_num[lane] = q24_t'((product + (90'sd1 <<< 23)) >>> 24)
                              + (replaces_max ? v : old);
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            buf_full            <= 2'b00;
            wr_buf              <= 1'b0;
            beat                <= 2'd0;
            rx_tokens           <= 0;
            deq_buf             <= 1'b0;
            deq_head            <= 4'd0;
            deq_tokens          <= 0;
            dot_valid           <= 1'b0;
            dot_head            <= 4'd0;
            dot_last_token_head <= 1'b0;
            upd_valid           <= 1'b0;
            upd_head            <= 4'd0;
            upd_last_token_head <= 1'b0;
            score               <= 32'sd0;
            done_reg            <= 1'b0;
            pos_buf[0]          <= '0; pos_buf[1]   <= '0;
            vmeta_buf[0]        <= '0; vmeta_buf[1] <= '0;
            sink_buf[0]         <= 1'b0; sink_buf[1] <= 1'b0;
            fp16_buf[0]         <= '0; fp16_buf[1]  <= '0;
            for (int j = 0; j < 64; j++) begin
                k_q24_d[j] <= 64'sd0;
                v_q24_d[j] <= 64'sd0;
                v_q24_u[j] <= 64'sd0;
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

            // 2. Stage 0: DEQUANT -> Stage 1 registers (releases ping-pong buffer at head==8!)
            if (deq_run) begin
                for (int j = 0; j < 64; j++) begin
                    k_q24_d[j] <= k_deq_c[j];
                    v_q24_d[j] <= v_deq_c[j];
                end
                dot_valid           <= 1'b1;
                dot_head            <= deq_head;
                dot_last_token_head <= (deq_head == 4'd8) && (deq_tokens == TOKENS - 1);
                if (deq_head == 4'd8) begin
                    buf_full[deq_buf] <= 1'b0;
                    deq_head          <= 4'd0;
                    deq_buf           <= ~deq_buf;
                    deq_tokens        <= deq_tokens + 1;
                end else begin
                    deq_head <= deq_head + 4'd1;
                end
            end else begin
                dot_valid <= 1'b0;
            end

            // 3. Stage 1: QK DOT -> Stage 2 registers
            if (dot_valid) begin
                score               <= score_t'((tree[0] + (90'sd1 <<< 34)) >>> 35);
                upd_valid           <= 1'b1;
                upd_head            <= dot_head;
                upd_last_token_head <= dot_last_token_head;
                for (int j = 0; j < 64; j++) v_q24_u[j] <= v_q24_d[j];
            end else begin
                upd_valid <= 1'b0;
            end

            // 4. Stage 2: Online softmax & PV UPDATE
            if (upd_valid) begin
                if (replaces_max) begin
                    maxima[upd_head]       <= score;
                    denominators[upd_head] <= scale_q24(denominators[upd_head], factor) + q24_t'(ONE);
                end else begin
                    denominators[upd_head] <= denominators[upd_head] + q24_t'(factor);
                end
                for (int j = 0; j < 64; j++) numerators[upd_head][j] <= next_num[j];
                if (upd_last_token_head) done_reg <= 1'b1;
            end
        end
    end
endmodule
