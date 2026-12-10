`timescale 1ns/1ps
module tb_reciprocal;
    import kv_math::*;
    logic clk=0, rst_n=0, ready0=0, ready1=0;
    always #1 clk=~clk;
    wire [3:0] rd_head, head;
    wire [5:0] rd_lane, lane;
    score_t max0=0, max1=0;
    q24_t den0, den1, num0, num1=0, rd_den, out_den, out_num;
    logic output_valid, finished, output_ready=0;
    logic signed [31:0] output_word;
    logic [87:0] expected;
    logic signed [31:0] expected_word;
    integer seen=0, cycle=0, corrected_count=0;
    logic holding=0;
    logic [41:0] held;

    kv_root dut(
        .clk(clk), .rst_n(rst_n), .ready0(ready0), .ready1(ready1),
        .rd_head(rd_head), .rd_lane(rd_lane),
        .head(head), .lane(lane),
        .max0(max0), .max1(max1),
        .den0(den0), .den1(den1), .num0(num0), .num1(num1),
        .output_valid(output_valid), .finished(finished),
        .output_ready(output_ready), .output_word(output_word)
    );

    // Shard read port driven by (rd_head, rd_lane)
    assign den0   = q24_t'(ONE);
    assign den1   = (rd_head[0] ? (64'sd1<<36) : q24_t'(ONE)) + 64'sd73 + q24_t'(rd_head)*4;
    assign rd_den = den0 + den1;
    always_comb begin
        case(rd_lane[2:0])
            0: num0 = 0;
            1: num0 = rd_den;
            2: num0 = -rd_den;
            3: num0 = rd_den + 1;
            4: num0 = -rd_den - 1;
            5: num0 = rd_den - 1;
            6: num0 = 64'sh8000000000000000;
            default: num0 = 64'sh7fffffffffffffff;
        endcase
    end

    // Expected oracle evaluated for output (head, lane)
    assign out_den = q24_t'(ONE) + (head[0] ? (64'sd1<<36) : q24_t'(ONE)) + 64'sd73 + q24_t'(head)*4;
    always_comb begin
        case(lane[2:0])
            0: out_num = 0;
            1: out_num = out_den;
            2: out_num = -out_den;
            3: out_num = out_den + 1;
            4: out_num = -out_den - 1;
            5: out_num = out_den - 1;
            6: out_num = 64'sh8000000000000000;
            default: out_num = 64'sh7fffffffffffffff;
        endcase
        expected = {$unsigned(out_num<0 ? -out_num : out_num), 24'b0} / 88'($unsigned(out_den));
        expected_word = out_num<0 ? -$signed(expected[31:0]) : $signed(expected[31:0]);
    end

    always @(negedge clk) if (rst_n) begin
        output_ready = cycle%13 >= 4;
    end

    always @(posedge clk) if(rst_n) begin
        cycle++;
        if (output_valid && output_ready) begin
            if(int'(head)*64+int'(lane)!=seen || output_word!==expected_word)
                $fatal(1,"head %0d lane %0d: actual %0d expected %0d",head,lane,output_word,expected_word);
            if(dut.corrected!=dut.candidate) corrected_count++;
            seen++;
        end
        if(holding && (!output_valid || {head,lane,output_word}!==held))
            $fatal(1,"stall instability");
        holding = output_valid && !output_ready;
        held    = {head,lane,output_word};
        if(finished) begin
            if(seen!=576 || corrected_count<100) $fatal(1,"missing correction coverage");
            $display("DIRECTED PASS: %0d words, %0d exact quotient corrections, %0d cycles",seen,corrected_count,cycle);
            $finish;
        end
        if(cycle>=10000) $fatal(1,"root timeout");
    end

    initial begin
        repeat(2) @(negedge clk);
        rst_n = 1;
        ready0 = 1;
        ready1 = 1;
    end
endmodule
