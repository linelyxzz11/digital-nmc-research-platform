`timescale 1ns/1ps
module nmc_tile_sram #(
    parameter bit WIDE_WEIGHT = 0,
    parameter bit FAST_WEIGHT_WRITES = 0,
    parameter bit PINGPONG_WEIGHT = 0,
    localparam integer REQ_BYTES = FAST_WEIGHT_WRITES ? 16 : 4
) (
    input logic clk, rst_n,
    input logic compute_idle,
    input logic compute_weight_slot,
    input logic mem_req_valid,
    output wire mem_req_ready,
    input logic mem_req_write,
    input logic [15:0] mem_req_addr,
    input logic [8*REQ_BYTES-1:0] mem_req_wdata,
    input logic [REQ_BYTES-1:0] mem_req_wstrb,
    output wire [31:0] mem_rsp_rdata,
    output logic mem_rsp_valid,
    input logic mem_rsp_ready,
    output logic mem_rsp_error,
    output wire host_idle,
    input logic root_wr_valid,
    output wire root_wr_ready,
    input logic [15:0] root_wr_addr,
    input logic [3:0] root_wr_mask,
    input logic [127:0] root_wr_data,
    output wire root_wr_error,
    output wire root_wr_commit,
    input logic rd_enable,
    input logic [15:0] w_address, x_address,
    output logic rd_valid,
    output logic [31:0] w_data,
    output logic [7:0] x_data,
    input logic y_write,
    input logic [15:0] y_address,
    input logic [3:0] y_mask,
    input logic [127:0] y_data
);
    localparam integer W_ADDRESS_BITS = WIDE_WEIGHT ? 13 : 10;
    logic host_burst;
    logic [95:0] host_data_hi;
    logic [7:0] input_mem [0:1023];
    logic host_busy, host_write, host_bad, x_issue_done;
    logic [15:0] host_addr;
    logic [31:0] host_data, response_data;
    logic [3:0] host_strb;
    logic [1:0] host_byte, x_return_byte;
    logic x_return_valid;
    wire host_w = host_addr < 16'h1000 || (WIDE_WEIGHT && host_addr[15]);
    wire host_x = host_addr >= 16'h1000 && host_addr < 16'h1400;
    wire host_y = host_addr >= 16'h2000 && host_addr < 16'h2400;
    wire request_weight_region = mem_req_addr < 16'h1000 || (WIDE_WEIGHT && mem_req_addr[15]);
    wire request_region_ok = request_weight_region ||
        (mem_req_addr >= 16'h1000 && mem_req_addr < 16'h1400) ||
        (mem_req_addr >= 16'h2000 && mem_req_addr < 16'h2400);
    wire [15:0] extended_strobe = 16'(mem_req_wstrb);
    wire [127:0] extended_data = 128'(mem_req_wdata);
    wire request_burst = |extended_strobe[15:4];
    wire request_bad_burst = request_burst && (!request_weight_region || !mem_req_write ||
        (|mem_req_addr[3:0]) || extended_strobe != 16'hffff);
    assign host_idle = !host_busy && !mem_rsp_valid;
    // The active weight slot remains owned by the task until LocalDone.
    // Only a complete aligned wide write to the other slot may overlap it.
    wire request_inactive_weight = PINGPONG_WEIGHT && WIDE_WEIGHT && FAST_WEIGHT_WRITES &&
        request_burst && !request_bad_burst && mem_req_addr[15] &&
        mem_req_addr[14]!=compute_weight_slot;
    assign mem_req_ready = rst_n && host_idle && (compute_idle || request_inactive_weight);
    // A Root transfer completes at its handshake edge, without a response bubble.
    // A held host response owns the ports too: its read data must stay stable.
    assign root_wr_ready = rst_n && compute_idle && host_idle && !mem_req_valid;
    logic root_bad;
    always @* begin
        root_bad = |root_wr_addr[1:0] || root_wr_mask == 0 ||
                   root_wr_addr < 16'h2000 || root_wr_addr >= 16'h2400;
        for (integer lane=0;lane<4;lane=lane+1)
            if (root_wr_mask[lane] &&
                ({1'b0,root_wr_addr} + 17'(4*lane)) > 17'h023fc)
                root_bad = 1;
    end
    assign root_wr_error = root_wr_valid && root_wr_ready && root_bad;
    assign root_wr_commit = root_wr_valid && root_wr_ready && !root_bad;

    // In serial mode Host and compute share a single W address mux.
    // A ping-pong task reserves one half while the Host can write the other.
    wire w_host_en = host_busy && !host_bad && host_w;
    wire w_port_en = rd_enable || w_host_en;
    wire w_port_write = w_host_en && host_write;
    // 0x8000..0xffff is a full-weight alias on wide Tiles. Low W addresses
    // still refer to the same first 4 KiB, with X/Y regions unchanged.
    wire [W_ADDRESS_BITS-1:0] w_port_addr = rd_enable ?
        w_address[W_ADDRESS_BITS+1:2] : host_addr[W_ADDRESS_BITS+1:2];
    if (PINGPONG_WEIGHT && WIDE_WEIGHT && FAST_WEIGHT_WRITES) begin : pingpong_weights
        // Two physical 16 KiB halves. Each half has four single-port stripes
        // and its own address mux, allowing one compute read and one burst
        // write in the same cycle when they target different halves.
        wire [127:0] burst_data = {host_data_hi,host_data};
        wire [31:0] read_data [0:7];
        logic [2:0] read_stripe;
        always_ff @(posedge clk) begin
            if (!rst_n) read_stripe <= 0;
            else if (rd_enable) read_stripe <= {w_address[14], w_address[3:2]};
            else if (w_host_en && !host_write) read_stripe <= {host_addr[14], host_addr[3:2]};
        end
        assign w_data = read_data[read_stripe];

        for (genvar slot=0;slot<2;slot=slot+1) begin : slots
            wire compute_port = rd_enable && w_address[14]==1'(slot);
            wire host_port = w_host_en && host_addr[14]==1'(slot);
            wire [9:0] address = compute_port ? w_address[13:4] : host_addr[13:4];
            wire [1:0] word_index = compute_port ? w_address[3:2] : host_addr[3:2];
            wire write = host_port && host_write;
            wire burst = write && host_burst;
            for (genvar stripe=0;stripe<4;stripe=stripe+1) begin : stripes
                logic [31:0] mem [0:1023];
                logic [31:0] stripe_read_data;
                wire enable = (compute_port || host_port) && (burst || word_index==2'(stripe));
                wire [31:0] data = burst ? burst_data[32*stripe +: 32] : host_data;
                wire [3:0] mask = burst ? 4'hf : host_strb;
                assign read_data[slot*4+stripe] = stripe_read_data;
                always_ff @(posedge clk) begin
                    if (!rst_n) stripe_read_data <= 0;
                    else if (enable) begin
                        if (write) begin
                            for (integer b=0;b<4;b=b+1)
                                if (mask[b]) mem[address][8*b +: 8] <= data[8*b +: 8];
                        end else stripe_read_data <= mem[address];
                    end
                end
            end
        end
    end else if (FAST_WEIGHT_WRITES) begin : striped_weights
        // Four single-port, 32-bit SRAM stripes retain the same total capacity.
        // An aligned 16-byte write hits each stripe once. Narrow accesses and
        // compute reads select one stripe using the low two word-address bits.
        wire [127:0] burst_data = {host_data_hi,host_data};
        wire [31:0] read_data [0:3];
        logic [1:0] read_stripe;
        always_ff @(posedge clk) begin
            if (!rst_n) read_stripe <= 0;
            else if (w_port_en && !w_port_write) read_stripe <= w_port_addr[1:0];
        end
        assign w_data = read_data[read_stripe];
        for (genvar stripe=0;stripe<4;stripe=stripe+1) begin : stripes
            logic [31:0] mem [0:(1<<(W_ADDRESS_BITS-2))-1];
            logic [31:0] stripe_read_data;
            wire stripe_burst = w_port_write && host_burst;
            wire stripe_enable = w_port_en && (stripe_burst || w_port_addr[1:0]==2'(stripe));
            wire [W_ADDRESS_BITS-3:0] stripe_addr = w_port_addr[W_ADDRESS_BITS-1:2];
            wire [31:0] stripe_data = stripe_burst ? burst_data[32*stripe +: 32] : host_data;
            wire [3:0] stripe_mask = stripe_burst ? 4'hf : host_strb;
            assign read_data[stripe] = stripe_read_data;
            always_ff @(posedge clk) begin
                if (!rst_n) stripe_read_data <= 0;
                else if (stripe_enable) begin
                    if (w_port_write) begin
                        for (integer b=0;b<4;b=b+1)
                            if (stripe_mask[b]) mem[stripe_addr][8*b +: 8] <= stripe_data[8*b +: 8];
                    end else stripe_read_data <= mem[stripe_addr];
                end
            end
        end
    end else begin : legacy_weights
        logic [31:0] mem [0:(1<<W_ADDRESS_BITS)-1];
        always_ff @(posedge clk) begin
            if (!rst_n) w_data <= 0;
            else if (w_port_en) begin
                if (w_port_write) begin
                    for (integer b=0;b<4;b=b+1)
                        if (host_strb[b]) mem[w_port_addr][8*b +: 8] <= host_data[8*b +: 8];
                end else w_data <= mem[w_port_addr];
            end
        end
    end

    wire x_host_en = host_busy && !host_bad && host_x && (host_write || !x_issue_done);
    wire x_port_en = rd_enable || x_host_en;
    wire x_port_write = x_host_en && host_write;
    wire [9:0] x_port_addr = rd_enable ? x_address[9:0] : {host_addr[9:2],host_byte};
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rd_valid <= 0; x_data <= 0;
            x_return_valid <= 0; x_return_byte <= 0;
        end else begin
            rd_valid <= rd_enable;
            x_return_valid <= x_host_en && !host_write;
            if (x_host_en && !host_write) x_return_byte <= host_byte;
            if (x_port_en) begin
                if (x_port_write) begin
                    if (host_strb[host_byte]) input_mem[x_port_addr] <= host_data[8*host_byte +: 8];
                end else x_data <= input_mem[x_port_addr];
            end
        end
    end

    // One outstanding external request; the narrow X port serializes bytes.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            host_busy <= 0; host_write <= 0; host_bad <= 0; x_issue_done <= 0;
            host_addr <= 0; host_data <= 0; host_strb <= 0; host_byte <= 0;
            host_burst <= 0; host_data_hi <= 0;
            mem_rsp_valid <= 0; response_data <= 0; mem_rsp_error <= 0;
        end else begin
            if (mem_rsp_valid && mem_rsp_ready) mem_rsp_valid <= 0;
            if (mem_req_valid && mem_req_ready) begin
                host_busy <= 1;
                host_write <= mem_req_write;
                host_bad <= |mem_req_addr[1:0] || !request_region_ok || request_bad_burst;
                host_burst <= request_burst;
                host_data_hi <= extended_data[127:32];
                host_addr <= mem_req_addr; host_data <= extended_data[31:0];
                host_strb <= extended_strobe[3:0]; host_byte <= 0; x_issue_done <= 0;
                response_data <= 0; mem_rsp_error <= 0;
            end
            if (host_busy) begin
                if (host_bad) begin
                    mem_rsp_error <= 1; host_busy <= 0; mem_rsp_valid <= 1;
                end else if (host_w || host_y) begin
                    host_busy <= 0; mem_rsp_valid <= 1;
                end else if (host_x && !x_issue_done) begin
                    if (host_byte == 3) begin
                        x_issue_done <= 1;
                        if (host_write) begin host_busy <= 0; mem_rsp_valid <= 1; end
                    end else host_byte <= host_byte + 1'b1;
                end
            end
            if (x_return_valid) begin
                response_data[8*x_return_byte +: 8] <= x_data;
                if (x_return_byte == 3) begin host_busy <= 0; mem_rsp_valid <= 1; end
            end
        end
    end

    // Compute owns a task through LocalDone; idle arbitration is Host > Root.
    // One mux precedes each physical Bank port, preserving single-port SRAMs.
    wire vector_write = y_write || root_wr_commit;
    wire [15:0] vector_address = y_write ? y_address : root_wr_addr;
    wire [3:0] vector_mask = y_write ? y_mask : root_wr_mask;
    wire [127:0] vector_data = y_write ? y_data : root_wr_data;
    wire [7:0] y_word = vector_address[9:2];
    wire [1:0] host_bank = host_addr[3:2];
    wire [5:0] host_row = host_addr[9:4];
    wire [31:0] host_y_data [0:3];
    for (genvar bank=0;bank<4;bank=bank+1) begin : result_banks
        logic [31:0] mem [0:63];
        logic [31:0] read_data;
        wire [1:0] lane = 2'(bank) - y_word[1:0];
        wire [7:0] word_index = y_word + {6'b0,lane};
        wire vector_bank_write = vector_write && vector_mask[lane];
        wire host_enable = host_busy && !host_bad && host_y && host_bank==2'(bank);
        wire port_enable = vector_bank_write || host_enable;
        wire port_write = vector_bank_write || (host_enable && host_write);
        wire [5:0] port_addr = vector_bank_write ? word_index[7:2] : host_row;
        wire [31:0] port_data = vector_bank_write ? vector_data[32*lane +: 32] : host_data;
        wire [3:0] port_strb = vector_bank_write ? 4'b1111 : host_strb;
        assign host_y_data[bank] = read_data;
        always_ff @(posedge clk) begin
            if (!rst_n) read_data <= 0;
            else if (port_enable) begin
                if (port_write) begin
                    for (integer b=0;b<4;b=b+1)
                        if (port_strb[b]) mem[port_addr][8*b +: 8] <= port_data[8*b +: 8];
                end else read_data <= mem[port_addr];
            end
        end
    end
    assign mem_rsp_rdata = host_write ? response_data :
                          host_w ? w_data : host_y ? host_y_data[host_bank] : response_data;
endmodule
