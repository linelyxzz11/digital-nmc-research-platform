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
    typedef enum logic [3:0] {
        WAIT, HEAD, RECIPROCAL, LANE, ESTIMATE, MULTIPLY_BACK, CORRECT, SEND, DONE
    } state_t;
    state_t state;
    logic first;
    weight_t multiplier;
    wire weight_t merge_factor=exp_neg(first ? $unsigned(33'(max0)-33'(max1)) :
                                              $unsigned(33'(max1)-33'(max0)));
    q24_t divisor, merged;
    logic [63:0] absolute_numerator, candidate;
    logic [88:0] reciprocal_dividend;
    logic [64:0] reciprocal, trial, reduced;
    logic [63:0] remainder;
    logic next_bit;
    logic [6:0] step;
    logic [63:0] multiplicand;
    logic [79:0] digits;
    logic [127:0] accumulator, accumulated;
    logic [79:0] limb_product;
    logic [63:0] corrected;
    logic sign;

    assign first=max0>=max1;
    assign output_valid=state==SEND;
    assign finished=state==DONE;
    assign merged=(first ? num0 : num1)+scale_q24(first ? num1 : num0,multiplier);

    // One restoring divide per head. Every nonempty local softmax has a
    // max term of 1.0, so divisor >= 2^24 and the reciprocal fits 65 bits.
    assign trial={remainder,reciprocal_dividend[88]};
    assign next_bit=trial>={1'b0,divisor};
    assign reduced=next_bit ? trial-{1'b0,divisor} : trial;

    // The same limb multiplier forms |num|*reciprocal and candidate*divisor.
    assign limb_product=multiplicand*digits[15:0];
    assign accumulated=accumulator+(128'(limb_product) << {step[2:0],4'b0});
    // With R=floor(2^88/divisor), the estimate is exact or one too small:
    // the unsigned target dividend (|num|<<24) is strictly less than 2^88.
    assign corrected=candidate+
        64'(accumulator+128'($unsigned(divisor))<=128'({absolute_numerator,24'b0}));

    always_ff @(posedge clk) begin
        if(!rst_n) begin
            state<=WAIT;
            head<=0; lane<=0; step<=0;
            divisor<=1; multiplier<=0; sign<=0; output_word<=0;
            reciprocal_dividend<=0; reciprocal<=0; remainder<=0;
            absolute_numerator<=0; candidate<=0;
            multiplicand<=0; digits<=0; accumulator<=0;
        end else case(state)
            WAIT: if(ready0 && ready1) state<=HEAD;
            HEAD: begin
                multiplier<=merge_factor;
                divisor<=(first ? den0 : den1)+scale_q24(first ? den1 : den0,merge_factor);
                reciprocal_dividend<={1'b1,88'b0};
                reciprocal<=0; remainder<=0; step<=0;
                state<=RECIPROCAL;
            end
            RECIPROCAL: begin
                reciprocal_dividend<={reciprocal_dividend[87:0],1'b0};
                reciprocal<={reciprocal[63:0],next_bit};
                remainder<=reduced[63:0];
                step<=step+1'b1;
                if(step==88) state<=LANE;
            end
            LANE: begin
                sign<=merged<0;
                absolute_numerator<=$unsigned(merged<0 ? -merged : merged);
                multiplicand<=$unsigned(merged<0 ? -merged : merged);
                digits<={15'b0,reciprocal};
                accumulator<=0; step<=0;
                state<=ESTIMATE;
            end
            ESTIMATE: begin
                if(step==4) begin
                    candidate<=accumulated[127:64];
                    multiplicand<=$unsigned(divisor);
                    digits<={16'b0,accumulated[127:64]};
                    accumulator<=0; step<=0;
                    state<=MULTIPLY_BACK;
                end else begin
                    accumulator<=accumulated;
                    digits<=digits>>16;
                    step<=step+1'b1;
                end
            end
            MULTIPLY_BACK: begin
                accumulator<=accumulated;
                digits<=digits>>16;
                step<=step+1'b1;
                if(step==3) state<=CORRECT;
            end
            CORRECT: begin
                output_word<=sign ? -$signed(corrected[31:0]) : $signed(corrected[31:0]);
                state<=SEND;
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
