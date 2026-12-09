`timescale 1ns/1ps
package kv_math;
    typedef logic signed [63:0] q24_t;
    typedef logic signed [31:0] score_t;
    typedef logic [24:0] weight_t;
    typedef logic signed [89:0] dot_t;
    localparam weight_t ONE = 25'd16777216;
    `include "exp_constants.svh"

    // Exact binary16 finite value represented with 24 fractional bits.
    function automatic q24_t half_q24(input logic [15:0] x);
        logic [10:0] mantissa;
        integer shift;
        q24_t value;
        mantissa = {(|x[14:10]),x[9:0]};
        shift = x[14:10] == 0 ? 0 : int'(x[14:10])-1;
        value = q24_t'({1'b0,mantissa}) <<< shift;
        return x[15] ? -value : value;
    endfunction

    function automatic logic [10:0] half_mantissa(input logic [15:0] x);
        return {(|x[14:10]),x[9:0]};
    endfunction

    function automatic integer half_shift(input logic [15:0] x);
        return x[14:10] == 0 ? 0 : int'(x[14:10])-1;
    endfunction

    // Q16 input, Q24 exp(-x). Interpolate the 1/64-step fractional table.
    function automatic weight_t exp_neg(input logic [32:0] x);
        logic [24:0] left, right, interp;
        logic [35:0] correction;
        logic [49:0] scaled;
        integer fraction;
        if (x >= (33'd24 << 16)) return 0;
        fraction = int'(x[15:10]);
        left = FRACTION_EXP[fraction];
        right = FRACTION_EXP[fraction+1];
        correction = (36'(left)-36'(right)) * x[9:0] + 36'd512;
        interp = left - weight_t'(correction >> 10);
        scaled = interp * INTEGER_EXP[x[20:16]] + (50'd1 << 23);
        return weight_t'(scaled >> 24);
    endfunction

    function automatic q24_t scale_q24(input q24_t x, input weight_t w);
        logic signed [89:0] product;
        product = x * $signed({1'b0,w});
        return q24_t'((product + (90'sd1 <<< 23)) >>> 24);
    endfunction
endpackage
