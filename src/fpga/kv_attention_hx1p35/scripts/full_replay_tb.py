"""Drive the FPGA stream top with the existing real 4K replay stimuli."""
import argparse
from pathlib import Path


def generate(path):
    source = path.read_text()
    anchor = "    string root;"
    assert source.count(anchor) == 1
    source = source.replace(anchor, anchor + """
    int q_count=0;
    wire q_valid=cycle>=8 && cycle%8==0 && q_count<18;
    wire q_ready, start_ready;
    wire [511:0] q_stream=(q_count<18) ? query[q_count/2][512*(q_count%2)+:512] : '0;
    wire [1:0] shard_done, busy, data_wait;
    wire [31:0] completed_cycles;
    assign {d1,d0}=shard_done;
    assign {b1,b0}=busy;
    assign {s1,s0}=data_wait;
    always @(posedge clk) if(rst_n && q_ready && q_valid) q_count<=q_count+1;
""")
    start = source.index("    kv_shard #(.TOKENS(2048))")
    end = source.index("    always @(posedge clk) if(rst_n) begin", start)
    source = source[:start] + """    kv_attention_stream accelerator(
        .clk(clk), .rst_n(rst_n), .start_valid(cycle==0), .start_ready(start_ready),
        .q_valid(q_valid), .q_ready(q_ready), .q_data(q_stream),
        .append_committed(cycle==conf[0]), .kv0_valid(v0), .kv1_valid(v1),
        .kv0_ready(r0), .kv1_ready(r1), .kv0_data(beat0), .kv1_data(beat1),
        .result_valid(ov), .result_last(), .done(done), .result_ready(ordy),
        .result_q24(y), .result_head(head), .result_lane(lane),
        .completed_cycles(completed_cycles), .shard_done(shard_done),
        .compute_busy(busy), .waiting_for_data(data_wait)
    );

""" + source[end:]
    terminal = '        if(done) begin\n'
    assert source.count(terminal) == 1
    return source.replace(terminal, terminal + """            if (q_count!=18 || completed_cycles!=last_output)
                $fatal(1,"query or hardware cycle counter mismatch");
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(generate(args.original))
