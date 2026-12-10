`timescale 1ns/1ps
// Pipelined shared-reciprocal attention Root.
// - Prefetches all 9 heads' merge factors and denominators in 9 cycles while
//   Head 0's reciprocal runs.
// - Radix-4 (2-bit/cycle) restoring reciprocal skips the 24 guaranteed-zero
//   MSBs (divisor >= 2^24), taking 33 cycles/head — completely overlapped with
//   the 64-cycle lane stream of the previous head.
// - 6-stage pipelined multiply-correct lane datapath (32x33 / 32x32 partial
//   products, 1 word/cycle steady-state throughput) with full stall stability
//   under output_ready backpressure.
module kv_root(
    input  logic clk, rst_n, ready0, ready1,
    output logic [3:0] rd_head,
    output logic [5:0] rd_lane,
    output logic [3:0] head,
    output logic [5:0] lane,
    input  kv_math::score_t max0, max1,
    input  kv_math::q24_t den0, den1, num0, num1,
    output logic output_valid, finished,
    input  logic output_ready,
    output logic signed [31:0] output_word
);
    import kv_math::*;

    typedef enum logic [1:0] {WAIT, RUN, DONE} root_state_t;
    root_state_t rstate;

    // -------------------------------------------------------------------------
    // Head metadata prefetcher (9 entries: first, merge_factor, divisor)
    // -------------------------------------------------------------------------
    logic       head_first   [0:8];
    weight_t    head_factor  [0:8];
    q24_t       head_divisor [0:8];
    logic [3:0] meta_head;
    logic       meta_done;

    wire first_comb = (max0 >= max1);
    wire weight_t merge_factor_comb = exp_neg(
        first_comb ? $unsigned(33'(max0) - 33'(max1))
                   : $unsigned(33'(max1) - 33'(max0))
    );
    wire q24_t merged_den_comb =
        (first_comb ? den0 : den1) +
        scale_q24(first_comb ? den1 : den0, merge_factor_comb);

    // -------------------------------------------------------------------------
    // Background 2-bit/cycle (radix-4) restoring reciprocal engine
    // Computes R = floor(2^88 / D) for D >= 2^24 in 33 cycles/head.
    // -------------------------------------------------------------------------
    logic [64:0] head_recip       [0:8];
    logic [8:0]  head_recip_valid;
    logic        recip_active;
    logic [3:0]  recip_head;
    logic [5:0]  recip_step; // 0: 1 bit (MSB bit 64), 1..32: 2 bits/cycle
    logic [63:0] recip_rem;
    logic [64:0] recip_shift;

    wire [63:0] recip_div = $unsigned(head_divisor[recip_head]);

    // Step A (1st restoring bit)
    wire [64:0] trial_a = {recip_rem, 1'b0};
    wire        bit_a   = (trial_a >= {1'b0, recip_div});
    wire [64:0] rem_a   = bit_a ? (trial_a - {1'b0, recip_div}) : trial_a;

    // Step B (2nd restoring bit, used for recip_step 1..32)
    wire [64:0] trial_b = {rem_a[63:0], 1'b0};
    wire        bit_b   = (trial_b >= {1'b0, recip_div});
    wire [64:0] rem_b   = bit_b ? (trial_b - {1'b0, recip_div}) : trial_b;

    // -------------------------------------------------------------------------
    // Fetch address & 6-stage multiply-correct pipeline
    // -------------------------------------------------------------------------
    logic [3:0] fetch_head;
    logic [5:0] fetch_lane;
    logic       fetch_done;

    // Stage 0: merge num0/num1 & abs
    logic        s0_valid;
    logic [3:0]  s0_head;
    logic [5:0]  s0_lane;
    logic        s0_sign;
    logic [63:0] s0_abs_num;

    // Stage 1: estimate multiply partial products (|num| * R)
    logic        s1_valid;
    logic [3:0]  s1_head;
    logic [5:0]  s1_lane;
    logic        s1_sign;
    logic [63:0] s1_abs_num;
    logic [63:0] s1_p00, s1_p10;
    logic [64:0] s1_p01, s1_p11;

    // Stage 2: estimate sum -> candidate
    logic        s2_valid;
    logic [3:0]  s2_head;
    logic [5:0]  s2_lane;
    logic        s2_sign;
    logic [63:0] s2_abs_num;
    logic [63:0] s2_candidate;

    // Stage 3: multiply-back partial products (candidate * D)
    logic        s3_valid;
    logic [3:0]  s3_head;
    logic [5:0]  s3_lane;
    logic        s3_sign;
    logic [63:0] s3_abs_num;
    logic [63:0] s3_candidate;
    logic [63:0] s3_b00, s3_b10, s3_b01, s3_b11;

    // Stage 4: multiply-back sum
    logic        s4_valid;
    logic [3:0]  s4_head;
    logic [5:0]  s4_lane;
    logic        s4_sign;
    logic [63:0] s4_abs_num;
    logic [63:0] s4_candidate;
    logic [127:0] s4_back_prod;

    // Stage 5: correction & sign restore (output register)
    logic        s5_valid;
    logic [3:0]  s5_head;
    logic [5:0]  s5_lane;
    logic signed [31:0] s5_word;
    logic [63:0] candidate;
    logic [63:0] corrected;

    // Combinational pipeline arithmetic
    wire pipe_advance = !s5_valid || output_ready;
    wire fetch_can_issue = (rstate == RUN) && meta_done && !fetch_done && head_recip_valid[fetch_head];

    // Read port mux: metadata sweep uses cycles 0..8, then lane fetcher owns it
    assign rd_head = (rstate == WAIT) ? 4'd0 :
                     (!meta_done)     ? meta_head : fetch_head;
    assign rd_lane = fetch_lane;

    // Stage 0 combinational merge
    wire q24_t fetch_merged =
        (head_first[fetch_head] ? num0 : num1) +
        scale_q24(head_first[fetch_head] ? num1 : num0, head_factor[fetch_head]);
    wire        fetch_sign = (fetch_merged < 0);
    wire [63:0] fetch_abs  = $unsigned(fetch_sign ? -fetch_merged : fetch_merged);

    // Stage 2 combinational estimate sum
    wire [127:0] est_sum =
        {64'b0, s1_p00} +
        {32'b0, s1_p10, 32'b0} +
        (128'(s1_p01) << 32) +
        (128'(s1_p11) << 64);

    // Stage 4 combinational multiply-back sum
    wire [127:0] back_sum =
        {64'b0, s3_b00} +
        {32'b0, s3_b10, 32'b0} +
        {32'b0, s3_b01, 32'b0} +
        {s3_b11, 64'b0};

    // Stage 5 combinational exact correction
    wire [63:0] s4_div = $unsigned(head_divisor[s4_head]);
    wire        s4_inc = (s4_back_prod + {64'b0, s4_div}) <= {40'b0, s4_abs_num, 24'b0};
    wire [63:0] s4_corrected = s4_candidate + {63'b0, s4_inc};
    wire signed [31:0] s4_word =
        s4_sign ? -$signed(s4_corrected[31:0]) : $signed(s4_corrected[31:0]);

    // Output assignments
    assign output_valid = s5_valid;
    assign head         = s5_head;
    assign lane         = s5_lane;
    assign output_word  = s5_word;
    assign finished     = (rstate == DONE);

    // -------------------------------------------------------------------------
    // Sequential control & datapath
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rstate           <= WAIT;
            meta_head        <= 4'd0;
            meta_done        <= 1'b0;
            head_recip_valid <= 9'b0;
            recip_active     <= 1'b0;
            recip_head       <= 4'd0;
            recip_step       <= 6'd0;
            recip_rem        <= 64'd0;
            recip_shift      <= 65'd0;
            fetch_head       <= 4'd0;
            fetch_lane       <= 6'd0;
            fetch_done       <= 1'b0;
            s0_valid         <= 1'b0;
            s0_head          <= 4'd0;
            s0_lane          <= 6'd0;
            s0_sign          <= 1'b0;
            s0_abs_num       <= 64'd0;
            s1_valid         <= 1'b0;
            s1_head          <= 4'd0;
            s1_lane          <= 6'd0;
            s1_sign          <= 1'b0;
            s1_abs_num       <= 64'd0;
            s1_p00           <= 64'd0;
            s1_p10           <= 64'd0;
            s1_p01           <= 65'd0;
            s1_p11           <= 65'd0;
            s2_valid         <= 1'b0;
            s2_head          <= 4'd0;
            s2_lane          <= 6'd0;
            s2_sign          <= 1'b0;
            s2_abs_num       <= 64'd0;
            s2_candidate     <= 64'd0;
            s3_valid         <= 1'b0;
            s3_head          <= 4'd0;
            s3_lane          <= 6'd0;
            s3_sign          <= 1'b0;
            s3_abs_num       <= 64'd0;
            s3_candidate     <= 64'd0;
            s3_b00           <= 64'd0;
            s3_b10           <= 64'd0;
            s3_b01           <= 64'd0;
            s3_b11           <= 64'd0;
            s4_valid         <= 1'b0;
            s4_head          <= 4'd0;
            s4_lane          <= 6'd0;
            s4_sign          <= 1'b0;
            s4_abs_num       <= 64'd0;
            s4_candidate     <= 64'd0;
            s4_back_prod     <= 128'd0;
            s5_valid         <= 1'b0;
            s5_head          <= 4'd0;
            s5_lane          <= 6'd0;
            s5_word          <= 32'sd0;
            candidate        <= 64'd0;
            corrected        <= 64'd0;
            for (int h = 0; h < 9; h++) begin
                head_first[h]   <= 1'b0;
                head_factor[h]  <= 25'd0;
                head_divisor[h] <= 64'sd1;
                head_recip[h]   <= 65'd0;
            end
        end else begin
            case (rstate)
                WAIT: begin
                    if (ready0 && ready1) begin
                        // Immediately capture head 0 metadata and launch reciprocal 0
                        head_first[0]   <= first_comb;
                        head_factor[0]  <= merge_factor_comb;
                        head_divisor[0] <= merged_den_comb;
                        meta_head       <= 4'd1;
                        meta_done       <= 1'b0;
                        recip_active    <= 1'b1;
                        recip_head      <= 4'd0;
                        recip_step      <= 6'd0;
                        recip_rem       <= 64'd1 << 23;
                        recip_shift     <= 65'd0;
                        rstate          <= RUN;
                    end
                end

                RUN: begin
                    // 1. Metadata sweep for heads 1..8
                    if (!meta_done) begin
                        head_first[meta_head]   <= first_comb;
                        head_factor[meta_head]  <= merge_factor_comb;
                        head_divisor[meta_head] <= merged_den_comb;
                        if (meta_head == 4'd8) begin
                            meta_done <= 1'b1;
                        end else begin
                            meta_head <= meta_head + 4'd1;
                        end
                    end

                    // 2. Background radix-4 reciprocal engine (never stalls on output backpressure)
                    if (recip_active) begin
                        if (recip_step == 6'd0) begin
                            recip_rem   <= rem_a[63:0];
                            recip_shift <= {64'b0, bit_a};
                            recip_step  <= 6'd1;
                        end else if (recip_step == 6'd32) begin
                            head_recip[recip_head]       <= {recip_shift[62:0], bit_a, bit_b};
                            head_recip_valid[recip_head] <= 1'b1;
                            if (recip_head == 4'd8) begin
                                recip_active <= 1'b0;
                            end else begin
                                recip_head  <= recip_head + 4'd1;
                                recip_step  <= 6'd0;
                                recip_rem   <= 64'd1 << 23;
                                recip_shift <= 65'd0;
                            end
                        end else begin
                            recip_rem   <= rem_b[63:0];
                            recip_shift <= {recip_shift[62:0], bit_a, bit_b};
                            recip_step  <= recip_step + 6'd1;
                        end
                    end

                    // 3. 6-stage multiply-correct pipeline (freezes cleanly when output stalled)
                    if (pipe_advance) begin
                        // Stage 0: fetch & merge
                        if (fetch_can_issue) begin
                            s0_valid   <= 1'b1;
                            s0_head    <= fetch_head;
                            s0_lane    <= fetch_lane;
                            s0_sign    <= fetch_sign;
                            s0_abs_num <= fetch_abs;
                            if (fetch_lane != 6'd63) begin
                                fetch_lane <= fetch_lane + 6'd1;
                            end else if (fetch_head != 4'd8) begin
                                fetch_lane <= 6'd0;
                                fetch_head <= fetch_head + 4'd1;
                            end else begin
                                fetch_done <= 1'b1;
                            end
                        end else begin
                            s0_valid <= 1'b0;
                        end

                        // Stage 1: |num| * R partial products
                        s1_valid   <= s0_valid;
                        s1_head    <= s0_head;
                        s1_lane    <= s0_lane;
                        s1_sign    <= s0_sign;
                        s1_abs_num <= s0_abs_num;
                        if (s0_valid) begin
                            s1_p00 <= s0_abs_num[31:0]  * head_recip[s0_head][31:0];
                            s1_p10 <= s0_abs_num[63:32] * head_recip[s0_head][31:0];
                            s1_p01 <= s0_abs_num[31:0]  * head_recip[s0_head][64:32];
                            s1_p11 <= s0_abs_num[63:32] * head_recip[s0_head][64:32];
                        end

                        // Stage 2: estimate sum -> candidate
                        s2_valid     <= s1_valid;
                        s2_head      <= s1_head;
                        s2_lane      <= s1_lane;
                        s2_sign      <= s1_sign;
                        s2_abs_num   <= s1_abs_num;
                        s2_candidate <= est_sum[127:64];

                        // Stage 3: candidate * D partial products
                        s3_valid     <= s2_valid;
                        s3_head      <= s2_head;
                        s3_lane      <= s2_lane;
                        s3_sign      <= s2_sign;
                        s3_abs_num   <= s2_abs_num;
                        s3_candidate <= s2_candidate;
                        if (s2_valid) begin
                            s3_b00 <= s2_candidate[31:0]  * head_divisor[s2_head][31:0];
                            s3_b10 <= s2_candidate[63:32] * head_divisor[s2_head][31:0];
                            s3_b01 <= s2_candidate[31:0]  * head_divisor[s2_head][63:32];
                            s3_b11 <= s2_candidate[63:32] * head_divisor[s2_head][63:32];
                        end

                        // Stage 4: multiply-back sum
                        s4_valid     <= s3_valid;
                        s4_head      <= s3_head;
                        s4_lane      <= s3_lane;
                        s4_sign      <= s3_sign;
                        s4_abs_num   <= s3_abs_num;
                        s4_candidate <= s3_candidate;
                        s4_back_prod <= back_sum;

                        // Stage 5: exact correction & sign restore
                        s5_valid  <= s4_valid;
                        s5_head   <= s4_head;
                        s5_lane   <= s4_lane;
                        s5_word   <= s4_word;
                        candidate <= s4_candidate;
                        corrected <= s4_corrected;

                        // Transition to DONE right after final word (8, 63) is accepted
                        if (s5_valid && output_ready && s5_head == 4'd8 && s5_lane == 6'd63) begin
                            s5_valid <= 1'b0;
                            rstate   <= DONE;
                        end
                    end
                end

                DONE: ;
                default: rstate <= WAIT;
            endcase
        end
    end
endmodule
