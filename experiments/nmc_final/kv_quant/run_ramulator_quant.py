"""Run real Ramulator 2.1 DDR4-1600K replays for quantized KV cache layouts."""
import argparse
import csv
import json
import math
import re
import subprocess
from pathlib import Path

BANKS = (0, 4, 8, 12, 1, 5, 9, 13)
BURST = 64
PAGE = 4096
ROW = 8192
ROWS_PER_BANK = 32768
CACHE_BYTES = 15 * 2**19  # 7.5 MiB
LAYERS = 30
PAST = 4096
ATTN_TOKENS = 4097
Q_HEADS = 9
HEAD_DIM = 64
TOTAL_MACS = 128

DDR4_CONFIG = Path(__file__).resolve().parents[1] / "baselines/ddr4_config.json"
REPLAY_BIN = Path("/tmp/nmc_kv_quant/replay_quant")

# Pareto candidates to replay on real DDR4-1600K
CONFIGS = [
    dict(name="fp16_baseline",         scheme="fp16",                  sink_fp16=0, bytes_per_token=768, append_bursts=12, shards=2, window=8),
    dict(name="int8_sym_tok_2s_w8",    scheme="int8_sym_tok",          sink_fp16=0, bytes_per_token=396, append_bursts=7,  shards=2, window=8),
    dict(name="int8_sym_tok_2s_w16",   scheme="int8_sym_tok",          sink_fp16=0, bytes_per_token=396, append_bursts=7,  shards=2, window=16),
    dict(name="int8_po2_tok_2s_w8",    scheme="int8_po2_tok",          sink_fp16=0, bytes_per_token=390, append_bursts=7,  shards=2, window=8),
    dict(name="int8_po2_tok_2s_w16",   scheme="int8_po2_tok",          sink_fp16=0, bytes_per_token=390, append_bursts=7,  shards=2, window=16),
    dict(name="int8_asym_tok_2s_w8",   scheme="int8_asym_tok",         sink_fp16=0, bytes_per_token=408, append_bursts=7,  shards=2, window=8),
    dict(name="k8v4_g32_s4_2s_w8",     scheme="k8sym_v4asym_g32",      sink_fp16=4, bytes_per_token=320, append_bursts=5,  shards=2, window=8),
    dict(name="k8v4_g32_s4_2s_w16",    scheme="k8sym_v4asym_g32",      sink_fp16=4, bytes_per_token=320, append_bursts=5,  shards=2, window=16),
    dict(name="k4v4_g32_s4_2s_w8",     scheme="k4asym_g32_v4asym_g32", sink_fp16=4, bytes_per_token=240, append_bursts=4,  shards=2, window=8),
    dict(name="k4v4_g32_s4_2s_w16",    scheme="k4asym_g32_v4asym_g32", sink_fp16=4, bytes_per_token=240, append_bursts=4,  shards=2, window=16),
    dict(name="k4v4_256b_s4_2s_w8",    scheme="k4asym_g32_v4asym_g32", sink_fp16=4, bytes_per_token=256, append_bursts=4,  shards=2, window=8),
    dict(name="kivi4_ch64_s4_2s_w8",   scheme="k4asym_ch64_v4asym_g32",sink_fp16=4, bytes_per_token=228, append_bursts=4,  shards=2, window=8),
    dict(name="kivi4_ch64_s4_2s_w16",  scheme="k4asym_ch64_v4asym_g32",sink_fp16=4, bytes_per_token=228, append_bursts=4,  shards=2, window=16),
]


def ceildiv(a, b):
    return (a + b - 1) // b


def dram_to_500mhz(dram_cycles, ingress_cycles):
    return ingress_cycles + (dram_cycles * 5 + 7) // 8


def controller_stat(path, name):
    result = re.findall(rf"^\s+{name}: (\S+)\s*$", path.read_text(), flags=re.M)
    assert len(result) == 1, (name, result)
    return float(result[0])


def generate_trace(bytes_per_token, sink_fp16, shards, path):
    sink_bytes = sink_fp16 * 768 * LAYERS
    rem_sram = CACHE_BYTES - sink_bytes
    warm_quant = min(PAST - sink_fp16, rem_sram // (LAYERS * bytes_per_token))
    warm_total = sink_fp16 + warm_quant
    bank_count = len(BANKS) // shards
    observed = {}
    shard_bursts = []
    with path.open("w") as f:
        for shard in range(shards):
            first = PAST * shard // shards
            past = PAST * (shard + 1) // shards
            pin = warm_total * (shard + 1) // shards - warm_total * shard // shards
            cold_tokens = past - first - pin
            cold_bytes = ceildiv(cold_tokens * bytes_per_token, BURST) * BURST
            assert cold_bytes > 0 and cold_bytes % BURST == 0
            shard_bursts.append(cold_bytes // BURST)
            assigned = BANKS[shard * bank_count:(shard + 1) * bank_count]
            for pos in range(0, cold_bytes, BURST):
                page, offset = divmod(pos, PAGE)
                local_page, slot = divmod(page, bank_count)
                bank = assigned[slot]
                bank_offset = local_page * PAGE + offset
                assert bank_offset < ROW * ROWS_PER_BANK
                addr = bank * ROW * ROWS_PER_BANK + bank_offset
                assert addr not in observed
                observed[addr] = (shard, bank)
                f.write(f"{shard} {bank} {addr}\n")
    return dict(
        warm_tokens=warm_total,
        cold_tokens=PAST - warm_total,
        total_bursts=len(observed),
        cold_read_bytes=len(observed) * BURST,
        shard_bursts=shard_bursts,
    )


def run_one(cfg, workdir):
    run_dir = workdir / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    trace = run_dir / "trace.txt"
    callbacks = run_dir / "callbacks.csv"
    stats = run_dir / "controller.yaml"

    tmeta = generate_trace(cfg["bytes_per_token"], cfg["sink_fp16"], cfg["shards"], trace)
    res = subprocess.run(
        [str(REPLAY_BIN), str(DDR4_CONFIG), str(trace), str(cfg["shards"]), str(cfg["window"]),
         str(cfg["append_bursts"]), str(callbacks), str(stats)],
        capture_output=True, text=True, check=True,
    )
    status = json.loads(res.stdout.splitlines()[-1])
    assert status["clock_ns"] == 1.25
    assert status["completed_reads"] == tmeta["total_bursts"]

    counts = {k: int(controller_stat(stats, k))
              for k in ("read_row_hits", "read_row_misses", "read_row_conflicts")}
    assert sum(counts.values()) == tmeta["total_bursts"]

    # Shared host link accounting (4 GB/s = 8 B/cycle @ 500 MHz)
    q_bytes = Q_HEADS * HEAD_DIM * 2  # 1,152 B
    output_bytes = Q_HEADS * HEAD_DIM * 4  # 2,304 B
    append_bytes = cfg["append_bursts"] * BURST
    ingress_cycles = ceildiv(cfg["shards"] * q_bytes + append_bytes, 8)

    dram_cycles = status["elapsed_cycles"]
    dram_ns = dram_cycles * 1.25
    append_done_500 = dram_to_500mhz(status["append_done_cycle"], ingress_cycles)
    last_cold_500 = dram_to_500mhz(dram_cycles, ingress_cycles)
    eff_gbps = tmeta["cold_read_bytes"] / ((dram_cycles - status["append_done_cycle"]) * 1.25)

    # Shard compute cycles (2 shards, 64 lanes/shard, 18 cycles/token for 9 heads x (DOT+UPDATE))
    tokens_per_shard = ceildiv(ATTN_TOKENS, cfg["shards"])
    shard_compute_cycles = tokens_per_shard * 18  # 36,882 for 2049 tokens
    # If FILL and COMPUTE are serialized (existing kv_shard.sv FSM):
    beats_per_tok = cfg["bytes_per_token"] / 64.0
    serial_shard_cycles = int(math.ceil(tokens_per_shard * (18 + beats_per_tok)))
    # With 1-token ping-pong buffer (overlaps FILL with DOT/UPDATE), shard floor is max(last_cold_500, append_done_500 + shard_compute_cycles)
    # Note: warm tokens can start as soon as ingress finishes (before append finishes, except last token)
    shard_done_pingpong = max(last_cold_500 + 20, ingress_cycles + shard_compute_cycles)
    shard_done_serial = max(last_cold_500 + 20, ingress_cycles + serial_shard_cycles)

    # Total RTL cycles with current reciprocal root (7,723 cyc) vs pipelined root (~1,000 cyc)
    total_cycles_cur_root = shard_done_pingpong + 7723
    total_us_cur_root = total_cycles_cur_root / 500.0
    total_cycles_opt_root = shard_done_pingpong + 1000
    total_us_opt_root = total_cycles_opt_root / 500.0

    # Fair apples-to-apples centralized 4 GB/s baseline with IDENTICAL quantization & 7.5 MiB SRAM
    central_mac_ns = ceildiv(2 * ATTN_TOKENS * Q_HEADS * HEAD_DIM, TOTAL_MACS) * 2.0  # 73,746 ns
    central_link_cold_ns = tmeta["cold_read_bytes"] / 4.0  # 4 B/ns = 4 GB/s
    central_fixed_ns = (q_bytes + output_bytes + append_bytes) / 4.0
    central_quant_us = (max(dram_ns, central_mac_ns, central_link_cold_ns) + central_fixed_ns) / 1000.0

    fp16_central_us = 722.016
    fp16_nmc_us = 254.022

    return dict(
        **cfg,
        **tmeta,
        dram_elapsed_cycles=dram_cycles,
        dram_append_done_cycles=status["append_done_cycle"],
        dram_drain_us=round(dram_ns / 1000.0, 3),
        effective_read_GBps=round(eff_gbps, 3),
        **counts,
        ingress_500mhz_cycles=ingress_cycles,
        append_done_500mhz_cycles=append_done_500,
        last_cold_read_500mhz_cycles=last_cold_500,
        shard_compute_cycles=shard_compute_cycles,
        compute_bound_pingpong=bool(ingress_cycles + shard_compute_cycles > last_cold_500),
        compute_bound_serial=bool(ingress_cycles + serial_shard_cycles > last_cold_500),
        modeled_total_cycles_cur_root=total_cycles_cur_root,
        modeled_total_us_cur_root=round(total_us_cur_root, 3),
        modeled_total_cycles_opt_root=total_cycles_opt_root,
        modeled_total_us_opt_root=round(total_us_opt_root, 3),
        central_quant_us=round(central_quant_us, 3),
        speedup_vs_fp16_nmc_cur_root=round(fp16_nmc_us / total_us_cur_root, 3),
        speedup_vs_fp16_central_cur_root=round(fp16_central_us / total_us_cur_root, 3),
        fair_speedup_vs_quant_central_cur_root=round(central_quant_us / total_us_cur_root, 3),
        speedup_vs_fp16_nmc_opt_root=round(fp16_nmc_us / total_us_opt_root, 3),
        fair_speedup_vs_quant_central_opt_root=round(central_quant_us / total_us_opt_root, 3),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=Path, default=Path("/tmp/nmc_kv_quant/ramulator_runs"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    results = []
    for cfg in CONFIGS:
        r = run_one(cfg, args.workdir)
        results.append(r)
        print(
            f"{r['name']:22s} | warm={r['warm_tokens']:4d} cold={r['total_bursts']:5d} | "
            f"DRAM={r['dram_drain_us']:6.2f}us ({r['effective_read_GBps']:5.2f} GB/s) | "
            f"cold500={r['last_cold_read_500mhz_cycles']:6d} vs comp={r['shard_compute_cycles']:5d} "
            f"({'COMP-BND' if r['compute_bound_pingpong'] else 'DRAM-BND'}) | "
            f"NMC={r['modeled_total_us_cur_root']:6.2f}us (optRoot={r['modeled_total_us_opt_root']:6.2f}us) | "
            f"vsFP16NMC={r['speedup_vs_fp16_nmc_cur_root']:.2f}x | "
            f"fairVsQCent({r['central_quant_us']:.1f}us)={r['fair_speedup_vs_quant_central_cur_root']:.2f}x",
            flush=True,
        )
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
