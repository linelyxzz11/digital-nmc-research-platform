"""Add a one-beat source lookahead to the existing real-FFN RTL testbench."""
import argparse
from pathlib import Path


def substitute_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def generate(source):
    text = source.read_text()
    text = substitute_once(text, "logic local_ingress,pingpong,prefetch;",
                           "logic local_ingress,pingpong,prefetch,pipeline_source;")
    text = substitute_once(text, "        pingpong=$test$plusargs(\"PINGPONG\");",
        '        pingpong=$test$plusargs("PINGPONG");\n'
        '        pipeline_source=$test$plusargs("PIPE_SOURCE");')
    text = substitute_once(text, "                    ready_cycle=cycle+2;",
        """                    // An isolated stream's first burst still needs both 8 B beats.
                    // For later bursts, stage their first beat on the same cycle
                    // that accepts the previous complete packet. Staging starts
                    // only after previous acceptance, so old payload is stable
                    // under backpressure and aggregate injection cannot exceed
                    // one 16 B packet every two cycles.
                    ready_cycle=cycle+((pipeline_source && index>0)?1:2);""")
    text = substitute_once(text, '$fdisplay(dram_fd,"%0d,%0d,8,16",phase,phase_weight_bytes);',
        '$fdisplay(dram_fd,"%0d,%0d,8,%0d",phase,phase_weight_bytes,pipeline_source?24:16);')
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(generate(args.source))
