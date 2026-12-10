`timescale 1ns/1ps
// Cycle-accurate shard throughput & KV delivery scaling testbench.
// Drives kv_shard (baseline or optimized) with synthetic or scaled-rate
// token streams at configurable BEATS_PER_TOKEN (12=FP16, 6=INT8, 3=INT4)
// and BEAT_INTERVAL (cycles between beats, modeling DRAM delivery rate).
module tb_shard_scaling #(
    parameter int TOKENS = 2049,
    parameter int BEATS_PER_TOKEN = 12,
    parameter int WARM_TOKENS = 171
);
    import kv_math::*;
    logic clk = 0, rst_n = 0;
    always #1 clk = ~clk;

    logic [1023:0] query [0:8];
    logic beat_valid, beat_ready, finished, compute_busy, waiting_for_data;
    logic [511:0] beat_data;
    score_t inspect_max;
    q24_t inspect_den, inspect_num;

    localparam int TOTAL_BEATS = TOKENS * BEATS_PER_TOKEN;
    localparam int WARM_BEATS  = WARM_TOKENS * BEATS_PER_TOKEN;
    localparam int COLD_BEATS  = TOTAL_BEATS - WARM_BEATS;

    integer total_dram_cycles = 119239;
    integer beat_idx = 0;
    integer cycle = 0;
    integer compute_cyc = 0;
    integer wait_cyc = 0;

    // Warm beats are immediately ready at cycle 0; cold beats arrive linearly
    // across [0, total_dram_cycles], matching Ramulator DDR4 sustained rate.
    integer due_cycle;
    always_comb begin
        if (beat_idx < WARM_BEATS) begin
            due_cycle = 0;
        end else if (beat_idx < TOTAL_BEATS) begin
            due_cycle = int'((64'(beat_idx - WARM_BEATS) * 64'(total_dram_cycles)) / 64'(COLD_BEATS));
        end else begin
            due_cycle = 0;
        end
        beat_valid = rst_n && (beat_idx < TOTAL_BEATS) && (cycle >= due_cycle);
        beat_data  = {32{16'h3c00}}; // 1.0 in FP16
    end

    kv_shard #(
        .TOKENS(TOKENS),
        .BEATS_PER_TOKEN(BEATS_PER_TOKEN)
    ) dut (
        .clk(clk), .rst_n(rst_n), .query(query),
        .beat_valid(beat_valid), .beat_ready(beat_ready), .beat_data(beat_data),
        .finished(finished), .compute_busy(compute_busy), .waiting_for_data(waiting_for_data),
        .inspect_head(4'd0), .inspect_lane(6'd0),
        .inspect_max(inspect_max), .inspect_den(inspect_den), .inspect_num(inspect_num)
    );

    always @(posedge clk) if (rst_n) begin
        if (beat_valid && beat_ready) beat_idx <= beat_idx + 1;
        if (compute_busy) compute_cyc <= compute_cyc + 1;
        if (waiting_for_data) wait_cyc <= wait_cyc + 1;
        if (finished) begin
            if (beat_idx != TOTAL_BEATS) $fatal(1, "incomplete beats: %0d/%0d", beat_idx, TOTAL_BEATS);
            $display("SCALING tokens=%0d beats_per_tok=%0d dram_cyc=%0d total_cyc=%0d compute_cyc=%0d wait_cyc=%0d",
                     TOKENS, BEATS_PER_TOKEN, total_dram_cycles, cycle, compute_cyc, wait_cyc);
            $finish;
        end
        if (cycle >= 250000) $fatal(1, "shard scaling timeout");
        cycle <= cycle + 1;
    end

    initial begin
        void'($value$plusargs("DRAM_CYC=%d", total_dram_cycles));
        for (int h = 0; h < 9; h++) query[h] = {64{16'h3c00}};
        repeat (2) @(negedge clk);
        rst_n = 1;
    end
endmodule
