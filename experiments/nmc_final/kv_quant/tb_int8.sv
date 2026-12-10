`timescale 1ns/1ps
// Full-system Verilator testbench for INT8-quantized 2-shard NMC attention
// driven by real SmolLM2-135M layer-0 Q/K/V and real Ramulator DDR4-1600K callbacks.
module tb_int8;
    import kv_math::*;
    localparam int TOK0 = 2048, TOK1 = 2049;
    localparam int BEATS_PER_TOK = 6;
    localparam int N0 = TOK0 * BEATS_PER_TOK;
    localparam int N1 = TOK1 * BEATS_PER_TOK;
    localparam int WARM0 = 330, WARM1 = 331;
    localparam int COLD = 21255;       // Exact Ramulator bursts (data + packed FP16 scales)
    localparam int APPEND_BURSTS = 7;  // ceil(396 / 64) = 7 bursts
    localparam int CACHE_SCRATCH = 524288;

    logic clk = 0, rst_n = 0;
    always #1 clk = ~clk;

    logic [1023:0] query[0:8];
    logic [511:0]  kv0[0:N0-1], kv1[0:N1-1];
    logic [95:0]   scl0[0:TOK0-1], scl1[0:TOK1-1];
    logic [511:0]  append_file[0:BEATS_PER_TOK-1], append_stage[0:BEATS_PER_TOK-1];
    integer due0[0:N0-1], due1[0:N1-1], arrival[0:COLD-1];
    integer conf[0:0];

    integer at0 = 0, at1 = 0, cycle = 0, arrived = 0, consumed = 0, max_staged = 0;
    integer compute0 = 0, compute1 = 0, wait0 = 0, wait1 = 0, done0_at = -1, done1_at = -1;
    integer first_output = -1, last_output = -1, output_count = 0, fd;
    integer append_beats = 0;
    integer cold_tok0_done = 0, cold_tok1_done = 0;

    logic v0, v1, r0, r1, d0, d1, b0, b1, s0, s1, ov, ordy, done;
    logic cold0, cold1, stress, stalled = 0;
    logic [511:0] beat0, beat1;
    logic [95:0]  cur_scl0, cur_scl1;
    logic [3:0] head;
    logic [5:0] lane;
    score_t m0, m1;
    q24_t den0, den1, num0, num1;
    logic signed [31:0] y, held;
    string root;

    always_comb begin
        v0 = 0; v1 = 0; beat0 = 0; beat1 = 0; cold0 = 0; cold1 = 0;
        cur_scl0 = 0; cur_scl1 = 0;
        if (at0 < N0) begin
            v0 = (cycle >= conf[0]) && (cycle >= due0[at0]);
            beat0 = kv0[at0];
            cur_scl0 = scl0[at0 / BEATS_PER_TOK];
            cold0 = at0 >= WARM0 * BEATS_PER_TOK;
        end
        if (at1 < N1) begin
            v1 = (cycle >= conf[0]) && (cycle >= due1[at1]);
            beat1 = (at1 < N1 - BEATS_PER_TOK) ? kv1[at1] : append_stage[at1 - (N1 - BEATS_PER_TOK)];
            cur_scl1 = scl1[at1 / BEATS_PER_TOK];
            cold1 = (at1 >= WARM1 * BEATS_PER_TOK) && (at1 < N1 - BEATS_PER_TOK);
        end
    end

    assign ordy = !stress || (cycle % 13 >= 4);

    kv_shard_int8 #(.TOKENS(TOK0)) first(
        .clk(clk), .rst_n(rst_n), .query(query), .beat_valid(v0), .beat_ready(r0),
        .beat_data(beat0), .token_scales(cur_scl0), .finished(d0),
        .compute_busy(b0), .waiting_for_data(s0),
        .inspect_head(head), .inspect_lane(lane),
        .inspect_max(m0), .inspect_den(den0), .inspect_num(num0)
    );
    kv_shard_int8 #(.TOKENS(TOK1)) second(
        .clk(clk), .rst_n(rst_n), .query(query), .beat_valid(v1), .beat_ready(r1),
        .beat_data(beat1), .token_scales(cur_scl1), .finished(d1),
        .compute_busy(b1), .waiting_for_data(s1),
        .inspect_head(head), .inspect_lane(lane),
        .inspect_max(m1), .inspect_den(den1), .inspect_num(num1)
    );
    kv_root merge(
        .clk(clk), .rst_n(rst_n), .ready0(d0), .ready1(d1),
        .head(head), .lane(lane), .max0(m0), .max1(m1), .den0(den0), .den1(den1),
        .num0(num0), .num1(num1), .output_valid(ov), .output_ready(ordy),
        .output_word(y), .finished(done)
    );

    always @(posedge clk) if (rst_n) begin
        if (stalled && (!ov || y !== held)) $fatal(1, "unstable result under backpressure");
        stalled = ov && !ordy;
        held = y;
        // 2x Q copies = 2304 B = 288 cycles at 8 B/cycle, then append beats every 8 cycles.
        if (append_beats < BEATS_PER_TOK && cycle == 296 + 8 * append_beats) begin
            append_stage[append_beats] = append_file[append_beats];
            append_beats++;
        end
        while (arrived < COLD && cycle >= arrival[arrived]) arrived++;
        if (v0 && r0) begin
            at0 <= at0 + 1;
            if (cold0) begin
                consumed++;
                if ((at0 % BEATS_PER_TOK) == BEATS_PER_TOK - 1) begin
                    cold_tok0_done++;
                    // Account for packed metadata bursts (3 bursts per 16 tokens; remainder at end)
                    if (cold_tok0_done % 16 == 0) consumed += 3;
                    else if (cold_tok0_done == TOK0 - WARM0) consumed += (10631 - (TOK0 - WARM0) * 6 - ((TOK0 - WARM0) / 16) * 3);
                end
            end
        end
        if (v1 && r1) begin
            at1 <= at1 + 1;
            if (cold1) begin
                consumed++;
                if ((at1 % BEATS_PER_TOK) == BEATS_PER_TOK - 1) begin
                    cold_tok1_done++;
                    if (cold_tok1_done % 16 == 0) consumed += 3;
                    else if (cold_tok1_done == (TOK1 - 1) - WARM1) consumed += (10624 - ((TOK1 - 1) - WARM1) * 6 - (((TOK1 - 1) - WARM1) / 16) * 3);
                end
            end
        end
        if (consumed > arrived) $fatal(1, "consumed a cold burst before DDR returned it");
        // Include 2x 792-byte ping-pong staging at the two shards + 384-byte scale block staging
        if ((arrived - consumed) * 64 + 1968 > max_staged)
            max_staged = (arrived - consumed) * 64 + 1968;
        if (max_staged > CACHE_SCRATCH) $fatal(1, "modeled ingress staging exceeds SRAM");
        if (b0) compute0++;
        if (b1) compute1++;
        if (s0 && cycle >= conf[0]) wait0++;
        if (s1 && cycle >= conf[0]) wait1++;
        if (d0 && done0_at < 0) done0_at = cycle;
        if (d1 && done1_at < 0) done1_at = cycle;
        if (ov && ordy) begin
            if (int'(head) * 64 + int'(lane) != output_count) $fatal(1, "unexpected output order");
            $fdisplay(fd, "%0d,%0d,%0d,%0d", head, lane, cycle, y);
            if (first_output < 0) first_output = cycle;
            last_output = cycle;
            output_count++;
        end
        if (done) begin
            if (at0 != N0 || at1 != N1 || arrived != COLD || consumed != COLD ||
                output_count != 576 || append_beats != BEATS_PER_TOK)
                $fatal(1, "incomplete workload: at0=%0d at1=%0d arr=%0d cons=%0d out=%0d",
                       at0, at1, arrived, consumed, output_count);
            $fclose(fd);
            $display("METRICS cycles=%0d done0=%0d done1=%0d first_output=%0d last_output=%0d max_staged_bytes=%0d compute0=%0d compute1=%0d wait0=%0d wait1=%0d",
                     cycle, done0_at, done1_at, first_output, last_output, max_staged, compute0, compute1, wait0, wait1);
            $display("ATTENTION INT8 RTL PASS");
            $finish;
        end
        if (cycle >= 200000) $fatal(1, "attention did not drain");
        cycle <= cycle + 1;
    end

    initial begin
        if (!$value$plusargs("CASE_DIR=%s", root)) $fatal(1, "missing CASE_DIR");
        stress = $test$plusargs("STRESS");
        $readmemh({root, "/q.hex"}, query);
        $readmemh({root, "/kv0.hex"}, kv0);
        $readmemh({root, "/kv1.hex"}, kv1);
        $readmemh({root, "/scl0.hex"}, scl0);
        $readmemh({root, "/scl1.hex"}, scl1);
        $readmemh({root, "/append.hex"}, append_file);
        $readmemh({root, "/ready0.hex"}, due0);
        $readmemh({root, "/ready1.hex"}, due1);
        $readmemh({root, "/arrivals.hex"}, arrival);
        $readmemh({root, "/config.hex"}, conf);
        fd = $fopen({root, "/rtl_output.csv"}, "w");
        $fdisplay(fd, "head,lane,cycle,value_q24");
        repeat (2) @(negedge clk);
        rst_n = 1;
    end
endmodule
