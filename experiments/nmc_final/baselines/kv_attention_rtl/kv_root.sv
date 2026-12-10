`timescale 1ns/1ps
module kv_root(
    input logic clk,rst_n,ready0,ready1,
    output logic [3:0] head,
    output logic [5:0] lane,
    input kv_math::score_t max0,max1,
    input kv_math::q24_t den0,den1,num0,num1,
    output logic output_valid, finished,
    input logic output_ready,
    output logic signed [31:0] output_word
);
    import kv_math::*;
    typedef enum logic [2:0] {WAIT, HEAD, LANE, DIVIDE, SEND, DONE} state_t;
    state_t state;
    logic first;
    weight_t multiplier;
    wire weight_t merge_factor=exp_neg(first ? $unsigned(33'(max0)-33'(max1)) :
                                              $unsigned(33'(max1)-33'(max0)));
    q24_t divisor, merged;
    logic signed [31:0] result;
    logic sign;
    logic [87:0] numerator, quotient;
    logic [64:0] remainder,trial, reduced;
    logic new_bit;
    logic [87:0] shifted_quotient;
    integer iteration;
    assign first = max0>=max1;
    assign output_valid=state==SEND;
    assign finished=state==DONE;
    assign output_word=result;
    assign merged = first ? num0+scale_q24(num1,multiplier)
                          : num1+scale_q24(num0,multiplier);
    assign trial={remainder[63:0],numerator[87]};
    assign new_bit=trial>={1'b0,divisor};
    assign reduced=new_bit ? trial-{1'b0,divisor} : trial;
    assign shifted_quotient={quotient[86:0],new_bit};

    always_ff @(posedge clk) begin
        if(!rst_n) begin
            state<=WAIT;
            head<=0; lane<=0; iteration<=0;
            numerator<=0; quotient<=0; remainder<=0;
            divisor<=1; multiplier<=0; sign<=0; result<=0;
        end else case(state)
            WAIT: if(ready0 && ready1) state<=HEAD;
            HEAD: begin
                multiplier<=merge_factor;
                divisor<=(first ? den0 : den1)+scale_q24(first ? den1 : den0,merge_factor);
                state<=LANE;
            end
            LANE: begin
                sign<=merged<0;
                numerator<={((merged<0)? -merged : merged),24'b0};
                quotient<=0; remainder<=0; iteration<=0;
                state<=DIVIDE;
            end
            DIVIDE: begin
                numerator<={numerator[86:0],1'b0};
                quotient<=shifted_quotient;
                remainder<=reduced;
                iteration<=iteration+1;
                if(iteration==87) begin
                    result<=sign ? -$signed(shifted_quotient[31:0])
                                 : $signed(shifted_quotient[31:0]);
                    state<=SEND;
                end
            end
            SEND: if(output_ready) begin
                if(lane!=63) begin lane<=lane+1'b1;state<=LANE;end
                else if(head!=8) begin lane<=0;head<=head+1'b1;state<=HEAD;end
                else state<=DONE;
            end
            DONE: ;
            default: state<=WAIT;
        endcase
    end
endmodule
