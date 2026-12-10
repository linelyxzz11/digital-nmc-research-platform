`timescale 1ns/1ps
// Accelerator boundary. A board-specific DMA or FIFO supplies the two
// ordered Bank-side KV streams and reports visibility of the KV append.
// External interface is 100% identical to the baseline wrapper.
module kv_attention_stream #(
    parameter int TOKENS0 = 2048,
    parameter int TOKENS1 = 2049
)(
    input  logic clk, rst_n,
    input  logic start_valid,
    output logic start_ready,
    input  logic q_valid,
    output logic q_ready,
    input  logic [511:0] q_data,
    input  logic append_committed,
    input  logic kv0_valid, kv1_valid,
    output logic kv0_ready, kv1_ready,
    input  logic [511:0] kv0_data, kv1_data,
    output logic result_valid, result_last, done,
    input  logic result_ready,
    output logic signed [31:0] result_q24,
    output logic [3:0] result_head,
    output logic [5:0] result_lane,
    output logic [31:0] completed_cycles,
    output logic [1:0] shard_done, compute_busy, waiting_for_data
);
    typedef enum logic [1:0] {IDLE, QUERY, RUN} state_t;
    state_t state;
    logic [4:0] q_beat;
    logic append_seen;
    logic [31:0] elapsed;
    logic [1023:0] query[0:8];
    logic shard0_ready, shard1_ready, core_valid, stream_open, core_reset_n;
    logic [3:0] rd_head;
    logic [5:0] rd_lane;
    kv_math::score_t max0, max1;
    kv_math::q24_t den0, den1, num0, num1;

    assign start_ready = rst_n && state==IDLE;
    assign q_ready = rst_n && state==QUERY;
    assign core_reset_n = rst_n && state==RUN;
    assign stream_open = core_reset_n && (append_seen || append_committed);
    assign kv0_ready = stream_open && shard0_ready;
    assign kv1_ready = stream_open && shard1_ready;
    assign result_valid = core_reset_n && core_valid;
    assign result_last = result_valid && result_head==8 && result_lane==63;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state<=IDLE;
            q_beat<=0;
            append_seen<=0;
            elapsed<=0;
            completed_cycles<=0;
            done<=0;
        end else begin
            done<=0;
            if (state!=IDLE) begin
                elapsed<=elapsed+1;
                if (append_committed) append_seen<=1;
            end
            case (state)
                IDLE: if (start_valid) begin
                    elapsed<=0;
                    q_beat<=0;
                    append_seen<=append_committed;
                    state<=QUERY;
                end
                QUERY: if (q_valid) begin
                    query[q_beat[4:1]][512*q_beat[0]+:512]<=q_data;
                    if (q_beat==17) state<=RUN;
                    else q_beat<=q_beat+1'b1;
                end
                RUN: if (result_last && result_ready) begin
                    completed_cycles<=elapsed+1;
                    done<=1;
                    state<=IDLE;
                end
                default: state<=IDLE;
            endcase
        end
    end

    kv_shard #(.TOKENS(TOKENS0)) first(
        .clk(clk), .rst_n(core_reset_n), .query(query),
        .beat_valid(kv0_valid && stream_open), .beat_ready(shard0_ready), .beat_data(kv0_data),
        .finished(shard_done[0]), .compute_busy(compute_busy[0]),
        .waiting_for_data(waiting_for_data[0]), .inspect_head(rd_head),
        .inspect_lane(rd_lane), .inspect_max(max0), .inspect_den(den0), .inspect_num(num0)
    );
    kv_shard #(.TOKENS(TOKENS1)) second(
        .clk(clk), .rst_n(core_reset_n), .query(query),
        .beat_valid(kv1_valid && stream_open), .beat_ready(shard1_ready), .beat_data(kv1_data),
        .finished(shard_done[1]), .compute_busy(compute_busy[1]),
        .waiting_for_data(waiting_for_data[1]), .inspect_head(rd_head),
        .inspect_lane(rd_lane), .inspect_max(max1), .inspect_den(den1), .inspect_num(num1)
    );
    kv_root merge(
        .clk(clk), .rst_n(core_reset_n), .ready0(shard_done[0]), .ready1(shard_done[1]),
        .rd_head(rd_head), .rd_lane(rd_lane),
        .head(result_head), .lane(result_lane), .max0(max0), .max1(max1),
        .den0(den0), .den1(den1), .num0(num0), .num1(num1),
        .output_valid(core_valid), .finished(),
        .output_ready(result_ready && core_reset_n), .output_word(result_q24)
    );
endmodule
