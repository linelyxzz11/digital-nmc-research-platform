"""Core FP16 physical address tables and Ramulator 2.1 DDR4-1600K replay helpers
for Sparse Top-K FP16 vs Dense KIVI-INT4 comparison."""
import json
import math
from pathlib import Path
import re
import subprocess

BANKS_8 = (0, 4, 8, 12, 1, 5, 9, 13)
BANKS_8_PHASE = ((0, 4, 8, 12), (9, 13, 1, 5))
BURST = 64
PAGE = 4096
ROW = 8192
ROWS_PER_BANK = 32768
FP16_PAIR_BYTES = 768
FP16_BURSTS_PER_TOK = 12
PAST = 4096
FP16_WARM_TOTAL = 341
FP16_COLD_TOTAL = PAST - FP16_WARM_TOTAL  # 3755
FP16_COLD_SHARD = (1878, 1877)


def ceildiv(a, b):
    return (a + b - 1) // b


def parse_stat(path, name):
    m = re.findall(rf"^\s+{name}: (\S+)\s*$", path.read_text(), flags=re.M)
    assert len(m) == 1, (name, m)
    return float(m[0])


def build_fp16_address_table(layout):
    """Build exact 45,060-burst physical DRAM address table for 2-shard FP16 cold KV.

    Returns:
      table[shard][t_local] -> list of 12 (bank, addr) tuples for that cold token.
    """
    table = [[[] for _ in range(FP16_COLD_SHARD[s])] for s in (0, 1)]
    observed = set()
    for shard in (0, 1):
        cold_toks = FP16_COLD_SHARD[shard]
        cold_bytes = cold_toks * FP16_PAIR_BYTES
        nbursts = cold_bytes // BURST
        if layout == "contiguous":
            assigned = BANKS_8[shard * 4:(shard + 1) * 4]
            pages_per_bank = ceildiv(ceildiv(cold_bytes, PAGE), 4)
            for i in range(nbursts):
                pos = i * BURST
                page, offset = divmod(pos, PAGE)
                slot, local_page = divmod(page, pages_per_bank)
                bank = assigned[slot]
                addr = bank * ROW * ROWS_PER_BANK + local_page * PAGE + offset
                assert addr not in observed
                observed.add(addr)
                table[shard][i // FP16_BURSTS_PER_TOK].append((bank, addr))
        elif layout == "page4k_interleaved":
            assigned = BANKS_8[shard * 4:(shard + 1) * 4]
            for i in range(nbursts):
                pos = i * BURST
                page, offset = divmod(pos, PAGE)
                local_page, slot = divmod(page, 4)
                bank = assigned[slot]
                addr = bank * ROW * ROWS_PER_BANK + local_page * PAGE + offset
                assert addr not in observed
                observed.add(addr)
                table[shard][i // FP16_BURSTS_PER_TOK].append((bank, addr))
        elif layout == "staggered_row8k_64B":
            assigned = BANKS_8_PHASE[shard]
            cursors = [slot * (ROW // 4) for slot in range(4)]
            for i in range(nbursts):
                slot = i % 4
                bank = assigned[slot]
                addr = bank * ROW * ROWS_PER_BANK + cursors[slot]
                cursors[slot] += BURST
                assert addr not in observed
                observed.add(addr)
                table[shard][i // FP16_BURSTS_PER_TOK].append((bank, addr))
        else:
            raise ValueError(f"Unknown layout: {layout}")
    assert len(observed) == FP16_COLD_TOTAL * FP16_BURSTS_PER_TOK == 45060
    return table


def write_sparse_trace(trace_path, cold_indices, layout, order="sorted",
                       sharding="contiguous", extra_meta_bursts=0):
    """Write a Ramulator trace for the selected cold token indices (each in 0..3754).

    Args:
      cold_indices: list of unique ints in [0, 3754] (in score-descending order if order='unsorted').
      layout: 'contiguous' | 'page4k_interleaved' | 'staggered_row8k_64B'
      order: 'sorted' (ascending token idx per shard) | 'unsorted' (preserve score order)
      sharding: 'contiguous' (0..1877 -> s0, 1878..3754 -> s1) | 'even_odd' (t%2 -> shard)
      extra_meta_bursts: optional Quest page min/max metadata bursts (split evenly across shards,
                         placed in staggered open rows at high row offset 4096 so no collision).
    """
    table = build_fp16_address_table(layout)
    seen = set()
    clean_idx = []
    for t in cold_indices:
        ti = int(t)
        assert 0 <= ti < FP16_COLD_TOTAL, f"cold index out of range: {ti}"
        if ti not in seen:
            seen.add(ti)
            clean_idx.append(ti)

    if order == "sorted":
        clean_idx = sorted(clean_idx)

    shard_tokens = [[], []]
    for ti in clean_idx:
        if sharding == "contiguous":
            if ti < FP16_COLD_SHARD[0]:
                shard_tokens[0].append(ti)
            else:
                shard_tokens[1].append(ti - FP16_COLD_SHARD[0])
        elif sharding == "even_odd":
            s = ti % 2
            # Map evenly into shard's local slot index [0..FP16_COLD_SHARD[s]-1]
            t_local = ti // 2
            assert t_local < FP16_COLD_SHARD[s]
            shard_tokens[s].append(t_local)
        else:
            raise ValueError(f"Unknown sharding: {sharding}")

    shard_bursts = [0, 0]
    with trace_path.open("w") as f:
        # Optional Quest metadata bursts (read first to score pages, staggered across BGs at row 4096)
        if extra_meta_bursts > 0:
            meta_per_shard = [extra_meta_bursts // 2, extra_meta_bursts - extra_meta_bursts // 2]
            for s in (0, 1):
                assigned = BANKS_8_PHASE[s]
                cursors = [4096 * ROW + slot * (ROW // 4) for slot in range(4)]
                for i in range(meta_per_shard[s]):
                    slot = i % 4
                    bank = assigned[slot]
                    addr = bank * ROW * ROWS_PER_BANK + cursors[slot]
                    cursors[slot] += BURST
                    f.write(f"{s} {bank} {addr}\n")
                    shard_bursts[s] += 1

        for s in (0, 1):
            for t_local in shard_tokens[s]:
                for bank, addr in table[s][t_local]:
                    f.write(f"{s} {bank} {addr}\n")
                    shard_bursts[s] += 1

    return dict(
        selected_cold_tokens=len(clean_idx),
        shard_cold_tokens=[len(shard_tokens[0]), len(shard_tokens[1])],
        extra_meta_bursts=extra_meta_bursts,
        shard_bursts=shard_bursts,
        total_bursts=sum(shard_bursts),
    )


def run_ramulator(replay_bin, config_path, trace_path, work_dir, window=8,
                  append_bursts=12, append_mode="serial_before", issue_mode="shared_pool",
                  append_bank=13):
    work_dir.mkdir(parents=True, exist_ok=True)
    callbacks = work_dir / "dram.csv"
    stats = work_dir / "dram_stats.yaml"
    res = subprocess.run([
        str(replay_bin), str(config_path), str(trace_path),
        "2", str(window), str(callbacks), str(stats),
        append_mode, issue_mode, str(append_bursts), str(append_bank),
    ], capture_output=True, text=True, check=True)
    status = json.loads(res.stdout.splitlines()[-1])
    callbacks.unlink(missing_ok=True)

    hits = int(parse_stat(stats, "read_row_hits"))
    misses = int(parse_stat(stats, "read_row_misses"))
    conflicts = int(parse_stat(stats, "read_row_conflicts"))
    avg_lat = parse_stat(stats, "avg_read_latency")
    refreshes = int(parse_stat(stats, "num_maintenance_reqs_served"))
    total_reads = status["completed_reads"]
    assert hits + misses + conflicts == total_reads
    elapsed = status["elapsed_cycles"]
    last_read = status["last_read_cycle"]
    clock_ns = status["clock_ns"]
    read_bytes = total_reads * BURST
    gbps = read_bytes / (elapsed * clock_ns)
    shard_last = status["shard_last_cycles"]
    return dict(
        completed_reads=total_reads,
        read_bytes=read_bytes,
        elapsed_dram_cycles=elapsed,
        last_read_dram_cycles=last_read,
        append_done_dram_cycles=status["append_done_cycle"],
        drain_us=round(elapsed * clock_ns / 1000.0, 3),
        effective_GBps=round(gbps, 3),
        read_row_hits=hits,
        read_row_misses=misses,
        read_row_conflicts=conflicts,
        row_hit_rate_pct=round(100.0 * hits / total_reads, 2),
        row_conflict_rate_pct=round(100.0 * conflicts / total_reads, 2),
        row_miss_rate_pct=round(100.0 * misses / total_reads, 2),
        avg_read_latency_dram=round(avg_lat, 2),
        refreshes=refreshes,
        shard_last_dram=shard_last,
        shard_tail_dram=max(shard_last) - min(shard_last),
        peak_outstanding=status["peak_outstanding"],
    )


def estimate_attn_rtl_500mhz(dram_res, warm_tokens, selected_cold_tokens,
                             shard_cold_tokens, append_bursts=12,
                             overlap_ingress=True, root_cycles=616,
                             cycles_per_token=12):
    """Estimate 500 MHz 4K Attention latency (using verified rtl-opt 616-cyc Root + ping-pong shard).

    For FP16 sparse:
      - Ingress: 2 * 1,152 B Q + 768 B append = 3,072 B -> 384 cyc @ 8 B/cyc.
      - Shard tokens processed: warm_shard + selected_cold_shard + (1 append on shard 1).
      - Ping-pong FP16 shard (`rtl-opt/kv_shard.sv`): 12 cyc/tok (12 beats FILL overlapped with 9 cyc DOT/UPDATE).
      - Root merge + reciprocal + output delivery: 616 cyc (verified `rtl-opt/kv_root.sv`).
    """
    ingress_cyc = ceildiv(2 * 1152 + append_bursts * BURST, 8)
    base = 0 if overlap_ingress else ingress_cyc
    last_cold_rtl = base + (dram_res["last_read_dram_cycles"] * 5 + 7) // 8
    append_rtl = base + (dram_res["append_done_dram_cycles"] * 5 + 7) // 8
    start_rtl = ingress_cyc if overlap_ingress else append_rtl

    warm_s0 = warm_tokens // 2
    warm_s1 = warm_tokens - warm_s0
    tok_s0 = warm_s0 + shard_cold_tokens[0]
    tok_s1 = warm_s1 + shard_cold_tokens[1] + 1  # +1 append token
    shard_compute_floor = start_rtl + max(tok_s0, tok_s1) * cycles_per_token + 20
    shard_done_rtl = max(last_cold_rtl + 20, append_rtl + 20, shard_compute_floor)
    total_rtl = shard_done_rtl + root_cycles
    return dict(
        ingress_rtl_cycles=ingress_cyc,
        start_rtl_cycle=start_rtl,
        last_cold_rtl_cycle=last_cold_rtl,
        append_rtl_cycle=append_rtl,
        shard_compute_floor_cycles=shard_compute_floor,
        shard_done_rtl_cycle=shard_done_rtl,
        root_cycles=root_cycles,
        total_rtl_cycles=total_rtl,
        total_us_at_500mhz=round(total_rtl / 500.0, 3),
    )
