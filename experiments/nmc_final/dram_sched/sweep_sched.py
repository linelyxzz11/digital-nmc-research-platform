"""Systematic DDR4-1600K DRAM scheduling, layout, window, and shard sweep."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
import subprocess

BANKS_8 = (0, 4, 8, 12, 1, 5, 9, 13)
BANKS_16 = (0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)
BURST = 64
PAGE = 4096
ROW = 8192
ROWS_PER_BANK = 32768
TOTAL_TOKENS = 4096
DEFAULT_WARM = 341


def ceildiv(a, b):
    return (a + b - 1) // b


def get_shard_banks(shards, use_16_banks=False, bg_phase_offset=False):
    banks = BANKS_16 if use_16_banks else BANKS_8
    bc = len(banks) // shards
    groups = []
    for s in range(shards):
        b = list(banks[s * bc:(s + 1) * bc])
        if bg_phase_offset and bc >= 4:
            # Rotate bank-group phase by 2 for odd shards so shard 0 and shard 1 hit different BGs
            shift = (2 * s) % bc
            b = b[shift:] + b[:shift]
        elif bg_phase_offset and bc == 2:
            shift = s % bc
            b = b[shift:] + b[:shift]
        groups.append(b)
    return groups


def generate_trace(path, shards, layout, pair_bytes=768, warm_tokens=DEFAULT_WARM,
                   total_tokens=TOTAL_TOKENS):
    use_16 = layout.startswith("all16_")
    bg_phase = ("bg" in layout) or ("staggered" in layout) or ("phase" in layout)
    shard_banks = get_shard_banks(shards, use_16_banks=use_16, bg_phase_offset=bg_phase)

    observed = {}
    counts = []
    with path.open("w") as f:
        for shard in range(shards):
            first = total_tokens * shard // shards
            past = total_tokens * (shard + 1) // shards
            pin = warm_tokens * (shard + 1) // shards - warm_tokens * shard // shards
            cold_bytes = (past - first - pin) * pair_bytes
            assert cold_bytes > 0 and cold_bytes % BURST == 0
            nbursts = cold_bytes // BURST
            counts.append(nbursts)
            assigned = shard_banks[shard]
            bc = len(assigned)

            if layout in ("contiguous", "page4k_baseline", "page4k_bg_phase", "row8k_bg_phase"):
                chunk_bytes = ROW if layout == "row8k_bg_phase" else PAGE
                pages_per_bank = ceildiv(ceildiv(cold_bytes, chunk_bytes), bc)
                for pos in range(0, cold_bytes, BURST):
                    page, offset = divmod(pos, chunk_bytes)
                    if layout == "contiguous":
                        slot, local_page = divmod(page, pages_per_bank)
                    else:
                        local_page, slot = divmod(page, bc)
                    bank = assigned[slot]
                    bank_offset = local_page * chunk_bytes + offset
                    assert bank_offset < ROW * ROWS_PER_BANK
                    addr = bank * ROW * ROWS_PER_BANK + bank_offset
                    assert addr not in observed
                    observed[addr] = (shard, bank)
                    f.write(f"{shard} {bank} {addr}\n")
            elif layout in (
                "stripe64B_bg", "stripe256B_bg", "stripe768B_tok_bg",
                "staggered_row8k_64B", "staggered_row8k_256B", "staggered_row8k_768B",
                "all16_staggered_64B", "all16_staggered_256B",
            ):
                if "64B" in layout:
                    stripe_bursts = 1
                elif "256B" in layout:
                    stripe_bursts = 4
                else:
                    stripe_bursts = pair_bytes // BURST  # 1 token
                staggered = "staggered" in layout
                cursors = [
                    (slot * (ROW // bc)) if staggered else 0
                    for slot in range(bc)
                ]
                # Ensure 64B alignment
                cursors = [(c // BURST) * BURST for c in cursors]
                for i in range(nbursts):
                    stripe_idx = i // stripe_bursts
                    slot = stripe_idx % bc
                    bank = assigned[slot]
                    bank_offset = cursors[slot]
                    cursors[slot] += BURST
                    assert bank_offset < ROW * ROWS_PER_BANK
                    addr = bank * ROW * ROWS_PER_BANK + bank_offset
                    assert addr not in observed
                    observed[addr] = (shard, bank)
                    f.write(f"{shard} {bank} {addr}\n")
            else:
                raise ValueError(f"Unknown layout: {layout}")
    return len(observed), counts


def parse_stat(path, name):
    m = re.findall(rf"^\s+{name}: (\S+)\s*$", path.read_text(), flags=re.M)
    assert len(m) == 1, (name, m)
    return float(m[0])


def run_one(replay_bin, config_path, work_dir, name, shards, window, layout,
            append_mode="serial_before", issue_mode="rr",
            pair_bytes=768, warm_tokens=DEFAULT_WARM, append_bank=13):
    run = work_dir / name
    run.mkdir(parents=True, exist_ok=True)
    trace = run / "trace.txt"
    callbacks = run / "callbacks.csv"
    stats = run / "stats.yaml"
    write_bursts = pair_bytes // BURST
    n_reads, shard_counts = generate_trace(
        trace, shards, layout, pair_bytes=pair_bytes, warm_tokens=warm_tokens
    )
    cmd = [
        str(replay_bin), str(config_path), str(trace),
        str(shards), str(window), str(callbacks), str(stats),
        append_mode, issue_mode, str(write_bursts), str(append_bank),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    status = json.loads(res.stdout.splitlines()[-1])
    assert status["completed_reads"] == n_reads
    row_hits = int(parse_stat(stats, "read_row_hits"))
    row_misses = int(parse_stat(stats, "read_row_misses"))
    row_conflicts = int(parse_stat(stats, "read_row_conflicts"))
    avg_read_lat = parse_stat(stats, "avg_read_latency")
    rq_avg = parse_stat(stats, "read_queue_len_avg")
    refreshes = int(parse_stat(stats, "num_maintenance_reqs_served"))
    elapsed = status["elapsed_cycles"]
    last_read = status["last_read_cycle"]
    clock_ns = status["clock_ns"]
    read_bytes = n_reads * BURST
    gbps = read_bytes / (elapsed * clock_ns)
    shard_last = status["shard_last_cycles"]
    # Convert to 500 MHz RTL cycle equivalents (matching prepare.py: 384 + ceil(dram*5/8))
    rtl_last_cold_serial_ingress = 384 + (last_read * 5 + 7) // 8
    rtl_last_cold_overlap_ingress = max(384, (last_read * 5 + 7) // 8)
    # Remove bulky callbacks.csv after verification unless requested
    callbacks.unlink(missing_ok=True)
    return dict(
        name=name, layout=layout, shards=shards, window=window,
        append_mode=append_mode, issue_mode=issue_mode, append_bank=append_bank,
        pair_bytes=pair_bytes, warm_tokens=warm_tokens,
        cold_reads=n_reads, read_bytes=read_bytes,
        elapsed_dram_cycles=elapsed, last_read_dram_cycles=last_read,
        append_done_dram_cycles=status["append_done_cycle"],
        drain_us=elapsed * clock_ns / 1000.0,
        effective_GBps=gbps,
        read_row_hits=row_hits, read_row_misses=row_misses,
        read_row_conflicts=row_conflicts, refreshes=refreshes,
        avg_read_lat_dram=avg_read_lat, read_queue_avg=rq_avg,
        peak_outstanding=status["peak_outstanding"],
        shard_last_dram=shard_last,
        shard_tail_dram=max(shard_last) - min(shard_last),
        rtl_last_cold_serial_ingress=rtl_last_cold_serial_ingress,
        rtl_last_cold_overlap_ingress=rtl_last_cold_overlap_ingress,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)

    jobs = []
    # Phase 1: 2-shard layout & window sweep (strict apples-to-apples: serial_before, rr, bank 13)
    layouts_2s = [
        "contiguous",
        "page4k_baseline",
        "page4k_bg_phase",
        "row8k_bg_phase",
        "stripe64B_bg",
        "stripe256B_bg",
        "stripe768B_tok_bg",
        "staggered_row8k_64B",
        "staggered_row8k_256B",
        "staggered_row8k_768B",
        "all16_staggered_64B",
    ]
    for layout in layouts_2s:
        for window in (8, 16, 32):
            jobs.append((f"s2_w{window}_{layout}", 2, window, layout, "serial_before", "rr", 768, DEFAULT_WARM, 13))

    # Phase 2: Issue policy sweep on top 2-shard layouts (w=8, 16, 32)
    for layout in ("page4k_baseline", "page4k_bg_phase", "staggered_row8k_64B", "staggered_row8k_256B"):
        for issue in ("bg_aware", "shared_pool", "shard1_first"):
            for window in (8, 16, 32):
                jobs.append((f"s2_w{window}_{layout}_{issue}", 2, window, layout, "serial_before", issue, 768, DEFAULT_WARM, 13))

    # Phase 3: 4-shard and 8-shard sweeps
    for shards in (4, 8):
        for window in (8, 16, 32):
            for layout in ("page4k_baseline", "page4k_bg_phase", "staggered_row8k_64B", "all16_staggered_64B"):
                if shards == 8 and layout in ("page4k_bg_phase", "staggered_row8k_64B"):
                    continue  # 1 bank per shard for 8-bank layouts
                jobs.append((f"s{shards}_w{window}_{layout}", shards, window, layout, "serial_before", "rr", 768, DEFAULT_WARM, 13))

    # Phase 4: Append overlap modes on best 2-shard layouts
    for layout in ("page4k_baseline", "staggered_row8k_64B"):
        for window in (8, 16, 32):
            for amode, abank in (("overlap_start", 13), ("overlap_start", 15), ("overlap_tail", 15)):
                jobs.append((f"s2_w{window}_{layout}_{amode}_b{abank}", 2, window, layout, amode, "rr", 768, DEFAULT_WARM, abank))

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(
            lambda j: run_one(args.replay, args.config, args.work, *j), jobs
        ))

    args.out.write_text(json.dumps(results, indent=2) + "\n")
    # Print concise summary sorted by elapsed_dram_cycles
    print(f"Completed {len(results)} Ramulator runs.")
    print(f"{'Name':<44} {'DRAM cyc':>9} {'GB/s':>7} {'Conf':>5} {'Miss':>5} {'Tail':>5} {'RTL_ser':>8} {'RTL_ovl':>8}")
    for r in sorted(results, key=lambda x: x["elapsed_dram_cycles"])[:30]:
        print(f"{r['name']:<44} {r['elapsed_dram_cycles']:>9} {r['effective_GBps']:>7.3f} "
              f"{r['read_row_conflicts']:>5} {r['read_row_misses']:>5} {r['shard_tail_dram']:>5} "
              f"{r['rtl_last_cold_serial_ingress']:>8} {r['rtl_last_cold_overlap_ingress']:>8}")
    print("\n--- Baseline reference ---")
    for r in results:
        if r["name"] in ("s2_w8_page4k_baseline", "s2_w8_contiguous", "s2_w8_page4k_bg_phase",
                         "s2_w8_staggered_row8k_64B", "s2_w16_staggered_row8k_64B", "s2_w32_staggered_row8k_64B"):
            print(f"{r['name']:<44} {r['elapsed_dram_cycles']:>9} {r['effective_GBps']:>7.3f} "
                  f"{r['read_row_conflicts']:>5} {r['read_row_misses']:>5} {r['shard_tail_dram']:>5} "
                  f"{r['rtl_last_cold_serial_ingress']:>8} {r['rtl_last_cold_overlap_ingress']:>8}")


if __name__ == "__main__":
    main()
