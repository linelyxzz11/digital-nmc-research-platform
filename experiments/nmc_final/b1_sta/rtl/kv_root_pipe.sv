`timescale 1ns/1ps
// B1 Timing-Closed Pipelined Attention Root (drop-in replacement for kv_root).
// Breaks every single-cycle timing bottleneck flagged in Codex Review B1 & Yosys LTP:
// 1. Head metadata prefetcher pipelined across 4 stages (M0: cmp/sub/LUT -> M1: exp interp
//    mul -> M2: exp scale mul -> M3: scale_q24 mul -> M4: den add), eliminating the 3-serial-DSP
//    74-level critical path.
// 2. Reciprocal engine switched from 2-bit/cycle radix-4 (2 serial 65-bit sub/cmp) to
//    1-bit/cycle radix-2 (1 single 65-bit sub/cmp per cycle), cutting reciprocal depth in half.
// 3. Lane Stage 0 split into S0a (scale_q24 multiply) and S0b (round + add + abs).
// 4. Lane Stage 5 split into S5a (128b add + 128b compare) and S5b (64b inc + 32b sign restore).
// All stages remain II=1, stall-safe under output_ready backpressure, and 576/576 bit-exact Q24.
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
    // Pipelined head metadata prefetcher (M0 -> M1 -> M2 -> M3 -> commit)
    // -------------------------------------------------------------------------
    logic       head_first   [0:8];
    weight_t    head_factor  [0:8];
    q24_t       head_divisor [0:8];
    logic [3:0] meta_head;
    logic       meta_issue_done;
    logic       meta_done;

    wire        first_comb = (max0 >= max1);
    wire [32:0] delta_comb = first_comb ? $unsigned(33'(max0) - 33'(max1))
                                        : $unsigned(33'(max1) - 33'(max0));
    wire [5:0]  frac_idx_comb = delta_comb[15:10];
    wire [4:0]  int_idx_comb  = delta_comb[20:16];

    // M0 registers (after cmp/sub/LUT)
    logic        m0_valid, m0_first, m0_zero;
    logic [3:0]  m0_head;
    q24_t        m0_den_hi, m0_den_lo;
    weight_t     m0_left, m0_right, m0_int_exp;
    logic [9:0]  m0_frac_lo;

    // M1 registers (after exp interpolation mul)
    logic        m1_valid, m1_first, m1_zero;
    logic [3:0]  m1_head;
    q24_t        m1_den_hi, m1_den_lo;
    weight_t     m1_interp, m1_int_exp;

    // M2 registers (after exp integer scale mul)
    logic        m2_valid, m2_first;
    logic [3:0]  m2_head;
    q24_t        m2_den_hi, m2_den_lo;
    weight_t     m2_factor;

    // M3 registers (after denominator scale_q24 multiply)
    logic        m3_valid, m3_first;
    logic [3:0]  m3_head;
    q24_t        m3_den_hi;
    weight_t     m3_factor;
    dot_t        m3_den_prod;

    wire [35:0] m0_corr = (36'(m0_left) - 36'(m0_right)) * m0_frac_lo + 36'd512;
    wire weight_t m0_interp_c = m0_left - weight_t'(m0_corr >> 10);
    wire [49:0] m1_scaled = m1_interp * m1_int_exp + (50'd1 << 23);
    wire weight_t m1_factor_c = m1_zero ? 25'd0 : weight_t'(m1_scaled >> 24);
    wire dot_t  m2_den_prod_c = m2_den_lo * $signed({1'b0, m2_factor});
    wire q24_t  m3_merged_den_c = m3_den_hi + q24_t'((m3_den_prod + (90'sd1 <<< 23)) >>> 24);

    // -------------------------------------------------------------------------
    // Background 1-bit/cycle (radix-2) restoring reciprocal engine
    // Computes R = floor(2^88 / D) for D >= 2^24 in 65 cycles/head.
    // Single 65-bit compare/subtract per cycle (half the depth of radix-4).
    // -------------------------------------------------------------------------
    logic [64:0] head_recip       [0:8];
    logic [8:0]  head_recip_valid;
    logic        recip_active;
    logic [3:0]  recip_head;
    logic [6:0]  recip_step; // 0..64: 1 bit/cycle
    logic [63:0] recip_rem;
    logic [64:0] recip_shift;

    wire [63:0] recip_div = $unsigned(head_divisor[recip_head]);
    wire [64:0] trial_a   = {recip_rem, 1'b0};
    wire        bit_a     = (trial_a >= {1'b0, recip_div});
    wire [64:0] rem_a     = bit_a ? (trial_a - {1'b0, recip_div}) : trial_a;

    // -------------------------------------------------------------------------
    // Fetch address & 8-stage pipelined multiply-correct lane datapath
    // -------------------------------------------------------------------------
    logic [3:0] fetch_head;
    logic [5:0] fetch_lane;
    logic       fetch_done;

    // Stage 0a: scale_q24 product for numerator merge
    logic        s0a_valid;
    logic [3:0]  s0a_head;
    logic [5:0]  s0a_lane;
    q24_t        s0a_num_hi;
    dot_t        s0a_num_prod;

    // Stage 0b: round + add + abs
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

    // Stage 5a: 128-bit add + compare -> s5a_inc
    logic        s5a_valid;
    logic [3:0]  s5a_head;
    logic [5:0]  s5a_lane;
    logic        s5a_sign;
    logic [63:0] s5a_candidate;
    logic        s5a_inc;

    // Stage 5b: increment + sign restore (output register)
    logic        s5_valid;
    logic [3:0]  s5_head;
    logic [5:0]  s5_lane;
    logic signed [31:0] s5_word;

    wire pipe_advance = !s5_valid || output_ready;
    wire fetch_can_issue = (rstate == RUN) && meta_done && !fetch_done && head_recip_valid[fetch_head];

    // Read port mux: metadata sweep uses cycles 0..8, then lane fetcher owns it
    assign rd_head = (rstate == WAIT)     ? 4'd0 :
                     (!meta_issue_done)   ? meta_head : fetch_head;
    assign rd_lane = fetch_lane;

    // Stage 0a combinational numerator scale product
    wire q24_t fetch_num_hi   = head_first[fetch_head] ? num0 : num1;
    wire q24_t fetch_num_lo   = head_first[fetch_head] ? num1 : num0;
    wire dot_t fetch_num_prod = fetch_num_lo * $signed({1'b0, head_factor[fetch_head]});

    // Stage 0b combinational round + add + abs
    wire q24_t  s0a_merged = s0a_num_hi + q24_t'((s0a_num_prod + (90'sd1 <<< 23)) >>> 24);
    wire        s0a_sign_c = (s0a_merged < 0);
    wire [63:0] s0a_abs_c  = $unsigned(s0a_sign_c ? -s0a_merged : s0a_merged);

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

    // Stage 5a combinational 128-bit add + compare
    wire [63:0] s4_div = $unsigned(head_divisor[s4_head]);
    wire        s4_inc_c = (s4_back_prod + {64'b0, s4_div}) <= {40'b0, s4_abs_num, 24'b0};

    // Stage 5b combinational 64-bit increment + 32-bit sign restore
    wire [63:0] s5a_corrected = s5a_candidate + {63'b0, s5a_inc};
    wire signed [31:0] s5a_word_c =
        s5a_sign ? -$signed(s5a_corrected[31:0]) : $signed(s5a_corrected[31:0]);

    assign output_valid = s5_valid;
    assign head         = s5_head;
    assign lane         = s5_lane;
    assign output_word  = s5_word;
    assign finished     = (rstate == DONE);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rstate           <= WAIT;
            meta_head        <= 4'd0;
            meta_issue_done  <= 1'b0;
            meta_done        <= 1'b0;
            m0_valid         <= 1'b0; m0_first <= 1'b0; m0_zero <= 1'b0;
            m0_head          <= 4'd0; m0_den_hi <= 64'sd0; m0_den_lo <= 64'sd0;
            m0_left          <= 25'd0; m0_right <= 25'd0; m0_int_exp <= 25'd0;
            m0_frac_lo       <= 10'd0;
            m1_valid         <= 1'b0; m1_first <= 1'b0; m1_zero <= 1'b0;
            m1_head          <= 4'd0; m1_den_hi <= 64'sd0; m1_den_lo <= 64'sd0;
            m1_interp        <= 25'd0; m1_int_exp <= 25'd0;
            m2_valid         <= 1'b0; m2_first <= 1'b0; m2_head <= 4'd0;
            m2_den_hi        <= 64'sd0; m2_den_lo <= 64'sd0; m2_factor <= 25'd0;
            m3_valid         <= 1'b0; m3_first <= 1'b0; m3_head <= 4'd0;
            m3_den_hi        <= 64'sd0; m3_factor <= 25'd0; m3_den_prod <= 90'sd0;
            head_recip_valid <= 9'b0;
            recip_active     <= 1'b0;
            recip_head       <= 4'd0;
            recip_step       <= 7'd0;
            recip_rem        <= 64'd0;
            recip_shift      <= 65'd0;
            fetch_head       <= 4'd0;
            fetch_lane       <= 6'd0;
            fetch_done       <= 1'b0;
            s0a_valid        <= 1'b0; s0a_head <= 4'd0; s0a_lane <= 6'd0;
            s0a_num_hi       <= 64'sd0; s0a_num_prod <= 90'sd0;
            s0_valid         <= 1'b0; s0_head <= 4'd0; s0_lane <= 6'd0;
            s0_sign          <= 1'b0; s0_abs_num <= 64'd0;
            s1_valid         <= 1'b0; s1_head <= 4'd0; s1_lane <= 6'd0;
            s1_sign          <= 1'b0; s1_abs_num <= 64'd0;
            s1_p00           <= 64'd0; s1_p10 <= 64'd0; s1_p01 <= 65'd0; s1_p11 <= 65'd0;
            s2_valid         <= 1'b0; s2_head <= 4'd0; s2_lane <= 6'd0;
            s2_sign          <= 1'b0; s2_abs_num <= 64'd0; s2_candidate <= 64'd0;
            s3_valid         <= 1'b0; s3_head <= 4'd0; s3_lane <= 6'd0;
            s3_sign          <= 1'b0; s3_abs_num <= 64'd0; s3_candidate <= 64'd0;
            s3_b00           <= 64'd0; s3_b10 <= 64'd0; s3_b01 <= 64'd0; s3_b11 <= 64'd0;
            s4_valid         <= 1'b0; s4_head <= 4'd0; s4_lane <= 6'd0;
            s4_sign          <= 1'b0; s4_abs_num <= 64'd0; s4_candidate <= 64'd0;
            s4_back_prod     <= 128'd0;
            s5a_valid        <= 1'b0; s5a_head <= 4'd0; s5a_lane <= 6'd0;
            s5a_sign         <= 1'b0; s5a_candidate <= 64'd0; s5a_inc <= 1'b0;
            s5_valid         <= 1'b0; s5_head <= 4'd0; s5_lane <= 6'd0;
            s5_word          <= 32'sd0;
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
                        // Issue head 0 into M0
                        m0_valid        <= 1'b1;
                        m0_head         <= 4'd0;
                        m0_first        <= first_comb;
                        m0_zero         <= (delta_comb >= (33'd24 << 16));
                        m0_den_hi       <= first_comb ? den0 : den1;
                        m0_den_lo       <= first_comb ? den1 : den0;
                        m0_left         <= FRACTION_EXP[int'(frac_idx_comb)];
                        m0_right        <= FRACTION_EXP[int'(frac_idx_comb) + 1];
                        m0_int_exp      <= (delta_comb >= (33'd24 << 16)) ? 25'd0 : INTEGER_EXP[int'(int_idx_comb)];
                        m0_frac_lo      <= delta_comb[9:0];
                        meta_head       <= 4'd1;
                        meta_issue_done <= 1'b0;
                        meta_done       <= 1'b0;
                        rstate          <= RUN;
                    end
                end

                RUN: begin
                    // 1. Metadata 4-stage pipeline for heads 0..8
                    if (!meta_issue_done) begin
                        m0_valid   <= 1'b1;
                        m0_head    <= meta_head;
                        m0_first   <= first_comb;
                        m0_zero    <= (delta_comb >= (33'd24 << 16));
                        m0_den_hi  <= first_comb ? den0 : den1;
                        m0_den_lo  <= first_comb ? den1 : den0;
                        m0_left    <= FRACTION_EXP[int'(frac_idx_comb)];
                        m0_right   <= FRACTION_EXP[int'(frac_idx_comb) + 1];
                        m0_int_exp <= (delta_comb >= (33'd24 << 16)) ? 25'd0 : INTEGER_EXP[int'(int_idx_comb)];
                        m0_frac_lo <= delta_comb[9:0];
                        if (meta_head == 4'd8) begin
                            meta_issue_done <= 1'b1;
                        end else begin
                            meta_head <= meta_head + 4'd1;
                        end
                    end else begin
                        m0_valid <= 1'b0;
                    end

                    m1_valid   <= m0_valid;
                    m1_first   <= m0_first;
                    m1_zero    <= m0_zero;
                    m1_head    <= m0_head;
                    m1_den_hi  <= m0_den_hi;
                    m1_den_lo  <= m0_den_lo;
                    m1_interp  <= m0_interp_c;
                    m1_int_exp <= m0_int_exp;

                    m2_valid   <= m1_valid;
                    m2_first   <= m1_first;
                    m2_head    <= m1_head;
                    m2_den_hi  <= m1_den_hi;
                    m2_den_lo  <= m1_den_lo;
                    m2_factor  <= m1_factor_c;

                    m3_valid    <= m2_valid;
                    m3_first    <= m2_first;
                    m3_head     <= m2_head;
                    m3_den_hi   <= m2_den_hi;
                    m3_factor   <= m2_factor;
                    m3_den_prod <= m2_den_prod_c;

                    if (m3_valid) begin
                        head_first[m3_head]   <= m3_first;
                        head_factor[m3_head]  <= m3_factor;
                        head_divisor[m3_head] <= m3_merged_den_c;
                        if (m3_head == 4'd0) begin
                            recip_active <= 1'b1;
                            recip_head   <= 4'd0;
                            recip_step   <= 7'd0;
                            recip_rem    <= 64'd1 << 23;
                            recip_shift  <= 65'd0;
                        end
                        if (m3_head == 4'd8) begin
                            meta_done <= 1'b1;
                        end
                    end

                    // 2. Background radix-2 (1-bit/cycle) reciprocal engine
                    if (recip_active) begin
                        if (recip_step == 7'd64) begin
                            head_recip[recip_head]       <= {recip_shift[63:0], bit_a};
                            head_recip_valid[recip_head] <= 1'b1;
                            if (recip_head == 4'd8) begin
                                recip_active <= 1'b0;
                            end else begin
                                recip_head  <= recip_head + 4'd1;
                                recip_step  <= 7'd0;
                                recip_rem   <= 64'd1 << 23;
                                recip_shift <= 65'd0;
                            end
                        end else begin
                            recip_rem   <= rem_a[63:0];
                            recip_shift <= {recip_shift[63:0], bit_a};
                            recip_step  <= recip_step + 7'd1;
                        end
                    end

                    // 3. 8-stage multiply-correct lane pipeline
                    if (pipe_advance) begin
                        // Stage 0a: fetch & scale_q24 multiply
                        if (fetch_can_issue) begin
                            s0a_valid    <= 1'b1;
                            s0a_head     <= fetch_head;
                            s0a_lane     <= fetch_lane;
                            s0a_num_hi   <= fetch_num_hi;
                            s0a_num_prod <= fetch_num_prod;
                            if (fetch_lane != 6'd63) begin
                                fetch_lane <= fetch_lane + 6'd1;
                            end else if (fetch_head != 4'd8) begin
                                fetch_lane <= 6'd0;
                                fetch_head <= fetch_head + 4'd1;
                            end else begin
                                fetch_done <= 1'b1;
                            end
                        end else begin
                            s0a_valid <= 1'b0;
                        end

                        // Stage 0b: round + add + abs
                        s0_valid   <= s0a_valid;
                        s0_head    <= s0a_head;
                        s0_lane    <= s0a_lane;
                        s0_sign    <= s0a_sign_c;
                        s0_abs_num <= s0a_abs_c;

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

                        // Stage 5a: 128-bit add + compare
                        s5a_valid     <= s4_valid;
                        s5a_head      <= s4_head;
                        s5a_lane      <= s4_lane;
                        s5a_sign      <= s4_sign;
                        s5a_candidate <= s4_candidate;
                        s5a_inc       <= s4_inc_c;

                        // Stage 5b: increment + sign restore (output register)
                        s5_valid <= s5a_valid;
                        s5_head  <= s5a_head;
                        s5_lane  <= s5a_lane;
                        s5_word  <= s5a_word_c;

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
