"""Sweep reduced KV bytes per token (768/448/384/256/192 B) under DDR4-1600K Ramulator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from sweep_sched import run_one

# 7.5 MiB warm KV SRAM across 30 layers = 262,144 B per layer
LAYER_SRAM_BYTES = 7864320 // 30  # 262,144 B


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)

    # (label, pair_bytes, warm_tokens)
    scenarios = []
    for pair_bytes in (768, 448, 384, 256, 192):
        expanded_warm = LAYER_SRAM_BYTES // pair_bytes
        scenarios.append((f"b{pair_bytes}_fixed341", pair_bytes, 341))
        if expanded_warm != 341:
            scenarios.append((f"b{pair_bytes}_sram{expanded_warm}", pair_bytes, expanded_warm))

    configs = [
        ("s2_w8_page4k_base", 2, 8, "page4k_baseline", "serial_before", "rr", 13),
        ("s2_w8_staggered64B", 2, 8, "staggered_row8k_64B", "serial_before", "rr", 13),
        ("s2_w16_staggered256B", 2, 16, "staggered_row8k_256B", "serial_before", "rr", 13),
        ("s4_w16_page4k_bg", 4, 16, "page4k_bg_phase", "serial_before", "rr", 13),
    ]

    jobs = []
    for slabel, pb, warm in scenarios:
        for clabel, shards, win, layout, amode, imode, abank in configs:
            name = f"{slabel}_{clabel}"
            jobs.append((name, shards, win, layout, amode, imode, pb, warm, abank))

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(
            lambda j: run_one(args.replay, args.config, args.work, *j), jobs
        ))

    # Add bottleneck analysis (DRAM vs 2-shard/4-shard RTL FILL+COMPUTE cycles)
    for r in results:
        beats = r["pair_bytes"] // 64
        tokens_per_shard = (4097 + r["shards"] - 1) // r["shards"]
        # Current kv_shard.sv: FILL (beats cycles) + 9 heads * 2 cycles (DOT+UPDATE) = beats + 18 cycles/token
        rtl_compute_only = tokens_per_shard * 18
        rtl_fill_plus_compute = tokens_per_shard * (beats + 18)
        # Ingress cycles for Q (2*1152 B for 2 shards, or shards*1152 B) + append (pair_bytes) @ 8 B/cyc
        ingress_cycles = (r["shards"] * 1152 + r["pair_bytes"]) // 8
        dram_rtl_cycles = ingress_cycles + (r["last_read_dram_cycles"] * 5 + 7) // 8
        r["beats_per_token"] = beats
        r["ingress_rtl_cycles"] = ingress_cycles
        r["dram_rtl_cycles"] = dram_rtl_cycles
        r["shard_compute_only_cycles"] = rtl_compute_only
        r["shard_fill_plus_compute_cycles"] = rtl_fill_plus_compute
        r["bottleneck"] = "DRAM" if dram_rtl_cycles >= rtl_fill_plus_compute else "SHARD_RTL"
        # Fair quantized centralized 4 GB/s link lower bound (us): (cold_bytes + 1152 + 2304 + pair_bytes) / 4000
        central_quant_us = (r["read_bytes"] + 1152 + 2304 + r["pair_bytes"]) / 4000.0
        r["central_same_quant_link_us"] = central_quant_us
        r["est_nmc_shard_done_us"] = max(dram_rtl_cycles, rtl_fill_plus_compute) / 500.0
        r["est_speedup_vs_same_quant_central"] = central_quant_us / r["est_nmc_shard_done_us"]

    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Completed {len(results)} quantized-KV Ramulator runs.\n")
    print(f"{'Scenario + Config':<42} {'Reads':>6} {'DRAM':>7} {'GB/s':>6} {'DRAM_rtl':>8} {'ShardRTL':>8} {'Bottleneck':<10} {'vsQCent':>7}")
    for r in results:
        if "s2_w8_staggered64B" in r["name"] or "s4_w16_page4k_bg" in r["name"]:
            print(f"{r['name']:<42} {r['cold_reads']:>6} {r['elapsed_dram_cycles']:>7} "
                  f"{r['effective_GBps']:>6.2f} {r['dram_rtl_cycles']:>8} "
                  f"{r['shard_fill_plus_compute_cycles']:>8} {r['bottleneck']:<10} "
                  f"{r['est_speedup_vs_same_quant_central']:>6.2f}x")


if __name__ == "__main__":
    main()
