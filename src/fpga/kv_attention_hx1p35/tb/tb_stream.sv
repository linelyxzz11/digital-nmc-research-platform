`timescale 1ns/1ps
module tb_stream;
    logic clk=0,rst_n=0;
    always #5 clk=~clk;
    logic start_valid, start_ready, q_valid, q_ready, append_committed;
    logic kv0_valid,kv1_valid,kv0_ready,kv1_ready;
    logic result_valid,result_last,done,result_ready;
    wire signed [31:0] result_q24;
    logic [511:0] q_data,kv0_data,kv1_data;
    logic [3:0] result_head;
    logic [5:0] result_lane;
    logic [31:0] completed_cycles;
    logic [1:0] shard_done,compute_busy,waiting_for_data;

    kv_attention_stream #(.TOKENS0(1),.TOKENS1(1)) dut(.*);

    task automatic transaction(input logic [15:0] v0, v1, input integer expected);
        integer seen, counter;
        logic stalled;
        logic [42:0] last_word;
        @(negedge clk);
        if(!start_ready) $fatal(1,"new request not accepted");
        start_valid=1;
        @(negedge clk);
        start_valid=0;
        q_valid=1;
        for(int i=0;i<18;i++) begin
            @(posedge clk);
            if(!q_ready || kv0_ready || kv1_ready) $fatal(1,"invalid query handshake");
            @(negedge clk);
        end
        q_valid=0;
        kv0_valid=1;
        kv1_valid=1;
        for(int i=0;i<3;i++) begin
            @(posedge clk);
            if(kv0_ready || kv1_ready) $fatal(1,"KV consumed before the append");
            @(negedge clk);
        end
        append_committed=1;
        for(int i=0;i<12;i++) begin
            kv0_data=i<6 ? '0 : {32{v0}};
            kv1_data=i<6 ? '0 : {32{v1}};
            @(posedge clk);
            if(!kv0_ready || !kv1_ready) $fatal(1,"KV handshake lost");
            @(negedge clk);
            append_committed=0;
        end
        kv0_valid=0;
        kv1_valid=0;

        counter=0;
        seen=0;
        stalled=0;
        while(seen<576) begin
            result_ready=counter%13>=4;
            @(posedge clk);
            if(stalled && (!result_valid || {result_last,result_head,result_lane,result_q24}!==last_word))
                $fatal(1,"unstable output on backpressure");
            stalled=result_valid && !result_ready;
            last_word={result_last,result_head,result_lane,result_q24};
            if(result_valid && result_ready) begin
                if(int'(result_head)*64+int'(result_lane)!=seen ||
                    result_q24 != expected || result_last!=(seen==575)) $fatal(1,"unexpected result");
                seen++;
            end
            @(negedge clk);
            counter++;
            if(counter>60000) $fatal(1,"execution timed out");
        end
        if(!done || !start_ready || completed_cycles==0) $fatal(1,"failed to rearm");
        $display("frame passed: %0d output words, %0d cycles",seen,completed_cycles);
    endtask

    initial begin
        start_valid=0;q_valid=0;append_committed=0;kv0_valid=0;kv1_valid=0;
        q_data=0;kv0_data=0;kv1_data=0;result_ready=0;
        repeat(2) @(negedge clk);
        rst_n=1;
        transaction(16'h3c00,16'h4000,25165824);
        transaction(16'hbc00,16'h3c00,0);
        $finish;
    end
endmodule
