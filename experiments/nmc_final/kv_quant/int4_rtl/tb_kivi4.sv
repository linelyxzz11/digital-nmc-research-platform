`timescale 1ns/1ps
// Full-system Verilator testbench for KIVI-INT4 (Ch64-K / g32-V + 4 FP16 sinks)
// 2-shard NMC attention combining kv_shard_kivi4.sv + rtl_opt/kv_root.sv (616-cyc Root)
// driven by real SmolLM2-135M layer-0 Q/K/V and real Ramulator DDR4-1600K callbacks.
module tb_kivi4;
    import kv_math::*;
    localparam int TOK0 = 2048, TOK1 = 2049;
    localparam int BEATS_PER_TOK = 3;   // 192 B data = 3 x 64B beats/token
    localparam int N0 = TOK0 * BEATS_PER_TOK;
    localparam int N1 = TOK1 * BEATS_PER_TOK;
    localparam int WARM0 = 570, WARM1 = 570; // 1,140 warm tokens total (4 FP16 sinks + 1,136 KIVI-INT4)
    localparam int MAX_COLD = 12000;
    localparam int NUM_TILES = 65;      // ceil(4097 / 64) = 65 tiles of 64 tokens
    localparam int CACHE_SCRATCH = 524288;

    logic clk = 0, rst_n = 0;
    always #1 clk = ~clk;

    logic [1023:0] query[0:8];
    logic [511:0]  kv0[0:N0-1], kv1[0:N1-1];
    logic [191:0]  vmeta0[0:TOK0-1], vmeta1[0:TOK1-1];
    logic [6143:0] sinks_fp16[0:3];
    logic [3071:0] ktile_sc[0:NUM_TILES-1], ktile_zp[0:NUM_TILES-1];
    logic [511:0]  append_file[0:BEATS_PER_TOK-1], append_stage[0:BEATS_PER_TOK-1];
    integer due0[0:N0-1], due1[0:N1-1], arrival[0:MAX_COLD-1];
    // conf[0]=shard_start_cycle, conf[1]=append_done_cycle, conf[2]=total_cold_bursts,
    // conf[3]=s0_cold_bursts, conf[4]=s1_cold_bursts
    integer conf[0:4];

    integer at0 = 0, at1 = 0, cycle = 0, arrived = 0, consumed = 0, max_staged = 0;
    integer compute0 = 0, compute1 = 0, wait0 = 0, wait1 = 0, done0_at = -1, done1_at = -1;
    integer first_output = -1, last_output = -1, output_count = 0, fd;
    integer append_beats = 0;
    integer cold_tok0_done = 0, cold_tok1_done = 0;
    integer s0_meta_consumed = 0, s1_meta_consumed = 0;

    logic v0, v1, r0, r1, d0, d1, b0, b1, s0, s1, ov, ordy, done;
    logic cold0, cold1, stress, stalled = 0;
    logic [511:0] beat0, beat1;
    logic [191:0] cur_vm0, cur_vm1;
    logic is_sink0;
    logic [6143:0] cur_sink_fp16;
    integer dot_tok0, dot_tok1;
    logic [3:0] rd_head, head;
    logic [5:0] rd_lane, lane;
    score_t m0, m1;
    q24_t den0, den1, num0, num1;
    logic signed [31:0] y, held;
    string root;

    // Tile index lookup for per-channel K metadata (tokens 4..4096 tiled in 64-token groups)
    wire integer gtok0 = dot_tok0;
    wire integer gtok1 = 2048 + dot_tok1;
    wire integer tile0 = (gtok0 >= 4) ? ((gtok0 - 4) / 64) : 0;
    wire integer tile1 = (gtok1 - 4) / 64;

    always_comb begin
        v0 = 0; v1 = 0; beat0 = 0; beat1 = 0; cold0 = 0; cold1 = 0;
        cur_vm0 = 0; cur_vm1 = 0; is_sink0 = 0; cur_sink_fp16 = 0;
        if (at0 < N0) begin
            v0 = (cycle >= conf[0]) && (cycle >= due0[at0]);
            beat0 = kv0[at0];
            cur_vm0 = vmeta0[at0 / BEATS_PER_TOK];
            is_sink0 = (at0 / BEATS_PER_TOK) < 4;
            if (is_sink0) cur_sink_fp16 = sinks_fp16[at0 / BEATS_PER_TOK];
            cold0 = at0 >= WARM0 * BEATS_PER_TOK;
        end
        if (at1 < N1) begin
            // Append token (last token on shard 1) gated by append_done_cycle (conf[1])
            v1 = (cycle >= conf[0]) && (cycle >= due1[at1]) &&
                 ((at1 < N1 - BEATS_PER_TOK) || (cycle >= conf[1]));
            beat1 = (at1 < N1 - BEATS_PER_TOK) ? kv1[at1] : append_stage[at1 - (N1 - BEATS_PER_TOK)];
            cur_vm1 = vmeta1[at1 / BEATS_PER_TOK];
            cold1 = (at1 >= WARM1 * BEATS_PER_TOK) && (at1 < N1 - BEATS_PER_TOK);
        end
    end

    assign ordy = !stress || (cycle % 13 >= 4);

    kv_shard_kivi4 #(.TOKENS(TOK0), .SINK_TOKENS(4)) first(
        .clk(clk), .rst_n(rst_n), .query(query), .beat_valid(v0), .beat_ready(r0),
        .beat_data(beat0), .v_meta(cur_vm0), .is_fp16_sink(is_sink0), .sink_kv_fp16(cur_sink_fp16),
        .k_tile_scale(ktile_sc[tile0]), .k_tile_zp(ktile_zp[tile0]), .dot_tok_idx(dot_tok0),
        .finished(d0), .compute_busy(b0), .waiting_for_data(s0),
        .inspect_head(rd_head), .inspect_lane(rd_lane),
        .inspect_max(m0), .inspect_den(den0), .inspect_num(num0)
    );
    kv_shard_kivi4 #(.TOKENS(TOK1), .SINK_TOKENS(0)) second(
        .clk(clk), .rst_n(rst_n), .query(query), .beat_valid(v1), .beat_ready(r1),
        .beat_data(beat1), .v_meta(cur_vm1), .is_fp16_sink(1'b0), .sink_kv_fp16(6144'd0),
        .k_tile_scale(ktile_sc[tile1]), .k_tile_zp(ktile_zp[tile1]), .dot_tok_idx(dot_tok1),
        .finished(d1), .compute_busy(b1), .waiting_for_data(s1),
        .inspect_head(rd_head), .inspect_lane(rd_lane),
        .inspect_max(m1), .inspect_den(den1), .inspect_num(num1)
    );
    kv_root merge(
        .clk(clk), .rst_n(rst_n), .ready0(d0), .ready1(d1),
        .rd_head(rd_head), .rd_lane(rd_lane), .head(head), .lane(lane),
        .max0(m0), .max1(m1), .den0(den0), .den1(den1),
        .num0(num0), .num1(num1), .output_valid(ov), .output_ready(ordy),
        .output_word(y), .finished(done)
    );

    always @(posedge clk) if (rst_n) begin
        if (stalled && (!ov || y !== held)) $fatal(1, "unstable result under backpressure");
        stalled = ov && !ordy;
        held = y;
        // 2x Q copies = 2304 B = 288 cycles at 8 B/cycle, then 3 append data beats every 8 cycles.
        if (append_beats < BEATS_PER_TOK && cycle == 296 + 8 * append_beats) begin
            append_stage[append_beats] = append_file[append_beats];
            append_beats++;
        end
        while (arrived < conf[2] && cycle >= arrival[arrived]) arrived++;
        if (v0 && r0) begin
            at0 <= at0 + 1;
            if (cold0) begin
                consumed++;
                if ((at0 % BEATS_PER_TOK) == BEATS_PER_TOK - 1) begin
                    cold_tok0_done++;
                    // Metadata bursts per 64-token tile: 12 K-meta + 24 V-meta = 36 bursts
                    if (cold_tok0_done % 64 == 0) begin
                        consumed += 36;
                        s0_meta_consumed += 36;
                    end else if (cold_tok0_done == TOK0 - WARM0) begin
                        consumed += (conf[3] - (TOK0 - WARM0) * BEATS_PER_TOK - s0_meta_consumed);
                    end
                end
            end
        end
        if (v1 && r1) begin
            at1 <= at1 + 1;
            if (cold1) begin
                consumed++;
                if ((at1 % BEATS_PER_TOK) == BEATS_PER_TOK - 1) begin
                    cold_tok1_done++;
                    if (cold_tok1_done % 64 == 0) begin
                        consumed += 36;
                        s1_meta_consumed += 36;
                    end else if (cold_tok1_done == (TOK1 - 1) - WARM1) begin
                        consumed += (conf[4] - ((TOK1 - 1) - WARM1) * BEATS_PER_TOK - s1_meta_consumed);
                    end
                end
            end
        end
        if (consumed > arrived) $fatal(1, "consumed a cold burst before DDR returned it (cons=%0d arr=%0d cyc=%0d)", consumed, arrived, cycle);
        // Include 2x (384B ping-pong + 48B vmeta + 768B ktile) = 2400B staging
        if ((arrived - consumed) * 64 + 2400 > max_staged)
            max_staged = (arrived - consumed) * 64 + 2400;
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
            if (at0 != N0 || at1 != N1 || arrived != conf[2] || consumed != conf[2] ||
                output_count != 576 || append_beats != BEATS_PER_TOK)
                $fatal(1, "incomplete workload: at0=%0d at1=%0d arr=%0d cons=%0d exp=%0d out=%0d",
                       at0, at1, arrived, consumed, conf[2], output_count);
            $fclose(fd);
            $display("METRICS cycles=%0d done0=%0d done1=%0d first_output=%0d last_output=%0d max_staged_bytes=%0d compute0=%0d compute1=%0d wait0=%0d wait1=%0d",
                     cycle, done0_at, done1_at, first_output, last_output, max_staged, compute0, compute1, wait0, wait1);
            $display("ATTENTION KIVI4 RTL PASS");
            $finish;
        end
        if (cycle >= 120000) $fatal(1, "attention did not drain");
        cycle <= cycle + 1;
    end

    initial begin
        if (!$value$plusargs("CASE_DIR=%s", root)) $fatal(1, "missing CASE_DIR");
        stress = $test$plusargs("STRESS");
        $readmemh({root, "/q.hex"}, query);
        $readmemh({root, "/kv0.hex"}, kv0);
        $readmemh({root, "/kv1.hex"}, kv1);
        $readmemh({root, "/vmeta0.hex"}, vmeta0);
        $readmemh({root, "/vmeta1.hex"}, vmeta1);
        $readmemh({root, "/sinks_fp16.hex"}, sinks_fp16);
        $readmemh({root, "/ktile_sc.hex"}, ktile_sc);
        $readmemh({root, "/ktile_zp.hex"}, ktile_zp);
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
