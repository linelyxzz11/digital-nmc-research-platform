`timescale 1ns/1ps
module kv_shard #(parameter integer TOKENS=2048)(
    input logic clk,rst_n,
    input logic [1023:0] query[0:8],
    input logic beat_valid,
    output logic beat_ready,
    input logic [511:0] beat_data,
    output logic finished, compute_busy, waiting_for_data,
    input logic [3:0] inspect_head,
    input logic [5:0] inspect_lane,
    output kv_math::score_t inspect_max,
    output kv_math::q24_t inspect_den, inspect_num
);
    import kv_math::*;
    typedef enum logic [1:0] {FILL, DOT, UPDATE, DONE} state_t;
    state_t state;
    logic [6143:0] position;
    logic [3:0] beat,head;
    integer token;
    score_t maxima[0:8];
    score_t score;
    q24_t denominators[0:8];
    q24_t numerators[0:8][0:63];
    dot_t tree[0:126];
    logic [1:0] kv_head;
    logic raises_max;
    weight_t factor;
    q24_t next_num[0:63];

    assign beat_ready=state==FILL;
    assign finished=state==DONE;
    assign compute_busy=state==DOT || state==UPDATE;
    assign waiting_for_data=state==FILL && !beat_valid;
    assign inspect_max=maxima[inspect_head];
    assign inspect_den=denominators[inspect_head];
    assign inspect_num=numerators[inspect_head][inspect_lane];
    assign kv_head=2'(head/4'd3);
    assign raises_max=score > maxima[head];
    assign factor = denominators[head]==0 ? 0 :
        exp_neg(raises_max ?
            $unsigned(33'(score) - 33'(maxima[head])) :
            $unsigned(33'(maxima[head]) - 33'(score)));

    for (genvar lane=0;lane<64;lane=lane+1) begin : products
        wire [15:0] q=query[head][16*lane+:16];
        wire [15:0] k=position[1024*int'(kv_head)+16*lane+:16];
        wire q24_t v=half_q24(position[3072+1024*int'(kv_head)+16*lane+:16]);
        wire q24_t old=numerators[head][lane];
        wire replaces_max=denominators[head]==0 || raises_max;
        // The same multiplier lanes are scheduled for QK and PV.
        wire q24_t lhs=state==DOT ? q24_t'({1'b0,half_mantissa(q)}) :
                       state==UPDATE ? (replaces_max ? old : v) : 0;
        wire signed [25:0] rhs=state==DOT ? $signed({15'b0,half_mantissa(k)}) :
                               $signed({1'b0,factor});
        wire dot_t product=lhs*rhs;
        wire dot_t magnitude=product <<< (half_shift(q)+half_shift(k));
        assign tree[63+lane] = state==DOT ? ((q[15]^k[15]) ? -magnitude : magnitude) : 0;
        assign next_num[lane] = q24_t'((product+(90'sd1<<<23)) >>> 24)
                              + (replaces_max ? v : old);
    end
    for (genvar node=0;node<63;node=node+1) begin : reduction
        assign tree[node]=tree[2*node+1]+tree[2*node+2];
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state<=FILL;
            token<=0;
            beat<=0;
            head<=0;
            position<=0;
            score<=0;
            for(int h=0;h<9;h++) begin
                maxima[h]<=0;
                denominators[h]<=0;
                for(int j=0;j<64;j++) numerators[h][j]<=0;
            end
        end else case(state)
            FILL: if (beat_valid) begin
                position[512*beat+:512]<=beat_data;
                beat<=beat+1'b1;
                if (beat==11) begin beat<=0;head<=0;state<=DOT;end
            end
            DOT: begin
                // Q48 product, sqrt(64)=8, then store a Q16 score.
                score<=score_t'((tree[0]+(90'sd1<<<34)) >>> 35);
                state<=UPDATE;
            end
            UPDATE: begin
                if (denominators[head]==0 || raises_max) begin
                    maxima[head]<=score;
                    denominators[head]<=scale_q24(denominators[head],factor)+q24_t'(ONE);
                end else begin
                    denominators[head]<=denominators[head]+q24_t'(factor);
                end
                for (int j=0;j<64;j++) numerators[head][j]<=next_num[j];
                if(head==8) begin
                    if (token==TOKENS-1) state<=DONE;
                    else begin token<=token+1;state<=FILL;end
                end else begin head<=head+1'b1;state<=DOT;end
            end
            DONE: ;
            default: state<=FILL;
        endcase
    end
endmodule
