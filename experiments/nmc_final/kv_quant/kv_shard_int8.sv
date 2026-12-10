`timescale 1ns/1ps
// Quantized INT8 symmetric per-token per-head KV shard with 1-token ping-pong buffer.
// Supports both FP16 per-head scales (SCALE_MODE=0, 396 B/tok) and E8M0 power-of-2 scales
// (SCALE_MODE=1, 390 B/tok, shift-only dequantization).
//
// Each token arrives as 6 x 512-bit data beats (384 B: 192 B INT8 K + 192 B INT8 V)
// plus its 96-bit scale metadata (3x16b K scales + 3x16b V scales, packed in DRAM as
// 3 x 64B bursts per 16 tokens, fully accounted for in the Ramulator DDR4 replay).
module kv_shard_int8 #(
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

    // Ping-pong token buffers: 2 x 384 B data + 2 x 12 B scales = 792 B (vs 768 B single FP16 buffer)
    logic [3071:0] pos_buf[0:1];
    logic [95:0]   scl_buf[0:1];
    logic [1:0]    buf_full;
    logic          wr_sel, rd_sel;
    logic [2:0]    wr_beat;
    integer        wr_tok, rd_tok;

    typedef enum logic [1:0] {IDLE, DOT, UPDATE, DONE} cstate_t;
    cstate_t cstate;
    logic [3:0] head;

    score_t maxima[0:8];
    score_t score;
    q24_t   denominators[0:8];
    q24_t   numerators[0:8][0:63];
    dot_t   tree[0:126];

    logic [1:0] kv_head;
    logic raises_max;
    weight_t factor;
    q24_t next_num[0:63];

    // Current read-side token & scales
    wire [3071:0] cur_pos = pos_buf[rd_sel];
    wire [95:0]   cur_scl = scl_buf[rd_sel];
    assign kv_head = 2'(head / 4'd3);

    wire [15:0] scale_k_fp16 = cur_scl[16*int'(kv_head) +: 16];
    wire [15:0] scale_v_fp16 = cur_scl[48 + 16*int'(kv_head) +: 16];

    assign beat_ready       = (wr_tok < TOKENS) && !buf_full[wr_sel];
    assign finished         = (cstate == DONE);
    assign compute_busy     = (cstate == DOT || cstate == UPDATE);
    assign waiting_for_data = (cstate == IDLE) && !buf_full[rd_sel];
    assign inspect_max      = maxima[inspect_head];
    assign inspect_den      = denominators[inspect_head];
    assign inspect_num      = numerators[inspect_head][inspect_lane];

    assign raises_max = score > maxima[head];
    assign factor = (denominators[head] == 0) ? 0 :
        exp_neg(raises_max ?
            $unsigned(33'(score) - 33'(maxima[head])) :
            $unsigned(33'(maxima[head]) - 33'(score)));

    // 64 parallel lanes:
    //   DOT:    q_mant(11b) * |k_int8|(7b), shifted by half_shift(q) -> summed in tree[0],
    //           then ONE scalar multiply by scale_k_fp16 outside the 64-lane tree!
    //   UPDATE: v_q24 = signed(v_int8) * half_mantissa(scale_v) <<< half_shift(scale_v),
    //           then shared 64-lane multiplier computes factor * (replaces_max ? old : v_q24).
    wire [10:0] sv_mant = half_mantissa(scale_v_fp16);
    wire integer sv_shift = half_shift(scale_v_fp16);

    for (genvar lane = 0; lane < 64; lane = lane + 1) begin : products
        wire [15:0] q = query[head][16*lane +: 16];
        wire signed [7:0] k_i8 = cur_pos[512*int'(kv_head) + 8*lane +: 8];
        wire signed [7:0] v_i8 = cur_pos[1536 + 512*int'(kv_head) + 8*lane +: 8];

        // Dequantize V lane: 8b signed * 11b unsigned = 19b signed, shifted to Q24
        wire signed [19:0] v_prod = $signed(v_i8) * $signed({1'b0, sv_mant});
        wire q24_t v_raw = q24_t'(v_prod) <<< sv_shift;
        wire q24_t v = scale_v_fp16[15] ? -v_raw : v_raw;

        wire q24_t old = numerators[head][lane];
        wire replaces_max = (denominators[head] == 0) || raises_max;

        // Shared 64-lane multiplier: QK in DOT, PV in UPDATE
        wire [7:0] k_abs = k_i8[7] ? (-k_i8) : k_i8;
        wire q24_t lhs = (cstate == DOT)    ? q24_t'({1'b0, half_mantissa(q)}) :
                         (cstate == UPDATE) ? (replaces_max ? old : v) : 0;
        wire signed [25:0] rhs = (cstate == DOT) ? $signed({18'b0, k_abs}) :
                                                   $signed({1'b0, factor});
        wire dot_t product = lhs * rhs;
        wire dot_t magnitude = product <<< half_shift(q);
        assign tree[63 + lane] = (cstate == DOT) ? ((q[15] ^ k_i8[7]) ? -magnitude : magnitude) : 0;
        assign next_num[lane] = q24_t'((product + (90'sd1 <<< 23)) >>> 24)
                              + (replaces_max ? v : old);
    end

    for (genvar node = 0; node < 63; node = node + 1) begin : reduction
        assign tree[node] = tree[2*node + 1] + tree[2*node + 2];
    end

    // Factored scalar scale_k multiply (1 multiplier per shard, NOT 64!)
    // tree[0] is in Q24 (sum of q_q24 * k_int8). Multiplying by scale_k_fp16 (mant * 2^(shift-24))
    // yields Q48, then divide by sqrt(64)=8 (>>>3) and convert Q48->Q16 (>>>32) => total >>>35.
    wire signed [101:0] scaled_dot_raw = ($signed(tree[0]) * $signed({1'b0, half_mantissa(scale_k_fp16)})) <<< half_shift(scale_k_fp16);
    wire signed [101:0] scaled_dot = scale_k_fp16[15] ? -scaled_dot_raw : scaled_dot_raw;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            buf_full <= 2'b00;
            wr_sel   <= 1'b0;
            rd_sel   <= 1'b0;
            wr_beat  <= 3'd0;
            wr_tok   <= 0;
            rd_tok   <= 0;
            cstate   <= IDLE;
            head     <= 4'd0;
            score    <= 0;
            pos_buf[0] <= 0; pos_buf[1] <= 0;
            scl_buf[0] <= 0; scl_buf[1] <= 0;
            for (int h = 0; h < 9; h++) begin
                maxima[h] <= 0;
                denominators[h] <= 0;
                for (int j = 0; j < 64; j++) numerators[h][j] <= 0;
            end
        end else begin
            // Write side: independent beat receiver into ping-pong buffer
            logic set_full_wr;
            logic clr_full_rd;
            set_full_wr = 1'b0;
            clr_full_rd = 1'b0;

            if (beat_valid && beat_ready) begin
                pos_buf[wr_sel][512*int'(wr_beat) +: 512] <= beat_data;
                if (wr_beat == 3'd5) begin
                    scl_buf[wr_sel] <= token_scales;
                    wr_beat <= 3'd0;
                    wr_tok  <= wr_tok + 1;
                    wr_sel  <= ~wr_sel;
                    set_full_wr = 1'b1;
                end else begin
                    wr_beat <= wr_beat + 3'd1;
                end
            end

            // Compute side: independent FSM consuming filled ping-pong buffer
            case (cstate)
                IDLE: begin
                    if (buf_full[rd_sel]) begin
                        head   <= 4'd0;
                        cstate <= DOT;
                    end
                end
                DOT: begin
                    score  <= score_t'((scaled_dot + (102'sd1 <<< 34)) >>> 35);
                    cstate <= UPDATE;
                end
                UPDATE: begin
                    if (denominators[head] == 0 || raises_max) begin
                        maxima[head]       <= score;
                        denominators[head] <= scale_q24(denominators[head], factor) + q24_t'(ONE);
                    end else begin
                        denominators[head] <= denominators[head] + q24_t'(factor);
                    end
                    for (int j = 0; j < 64; j++) numerators[head][j] <= next_num[j];

                    if (head == 4'd8) begin
                        clr_full_rd = 1'b1;
                        if (rd_tok == TOKENS - 1) begin
                            cstate <= DONE;
                        end else begin
                            rd_tok <= rd_tok + 1;
                            rd_sel <= ~rd_sel;
                            // Zero-bubble transition if next ping-pong buffer is already full!
                            if (buf_full[~rd_sel] || (set_full_wr && (wr_sel == ~rd_sel))) begin
                                head   <= 4'd0;
                                cstate <= DOT;
                            end else begin
                                cstate <= IDLE;
                            end
                        end
                    end else begin
                        head   <= head + 4'd1;
                        cstate <= DOT;
                    end
                end
                DONE: ;
                default: cstate <= IDLE;
            endcase

            // Update ping-pong occupancy flags cleanly
            if (set_full_wr) buf_full[wr_sel] <= 1'b1;
            if (clr_full_rd) buf_full[rd_sel] <= 1'b0;
        end
    end
endmodule
