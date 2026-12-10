"""Generate verified Ramulator 2.1 DDR4-1600K staggered_row8k_64B + causal Q-ingress prefetch + Bank-15 append traces
for the 3 winning quantized KV schemes from kv-quant (#13)."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess

BANKS_SHARD0 = (0, 4, 8, 12)   # BG 0, 1, 2, 3
BANKS_SHARD1 = (9, 13, 1, 5)   # BG 2, 3, 0, 1 (phase-offset by 2 BGs)
BURST = 64
ROW = 8192
ROWS_PER_BANK = 32768
CACHE_BYTES = 15 * 2**19  # 7.5 MiB
LAYERS = 30
PAST = 4096
Q_BYTES = 9 * 64 * 2  # 1,152 B

SCHEMES = [
    dict(
        scheme_id="int8_sym_tok",
        desc="INT8 sym FP16-scale (396 B/tok, 0 sinks, 661 warm, 3435 cold, 21255 bursts)",
        bytes_per_token=396,
        sink_fp16=0,
        append_bursts=7,
        expected_warm=661,
        expected_shard_bursts=[10631, 10624],
    ),
    dict(
        scheme_id="k8v4_g32_s4",
        desc="Mixed K8sym/V4asym-g32 + 4 FP16 sinks (320 B/tok = 5 bursts/tok, 813 warm, 3283 cold, 16415 bursts)",
        bytes_per_token=320,
        sink_fp16=4,
        append_bursts=5,
        expected_warm=813,
        expected_shard_bursts=[8210, 8205],
    ),
    dict(
        scheme_id="kivi4_ch64_s4",
        desc="KIVI INT4 Ch64-K / g32-V + 4 FP16 sinks (228 B/tok, 1140 warm, 2956 cold, 10532 bursts)",
        bytes_per_token=228,
        sink_fp16=4,
        append_bursts=4,
        expected_warm=1140,
        expected_shard_bursts=[5266, 5266],
    ),
]


def ceildiv(a, b):
    return (a + b - 1) // b


def parse_stat(path, name):
    m = re.findall(rf"^\s+{name}: (\S+)\s*$", path.read_text(), flags=re.M)
    assert len(m) == 1, (name, m)
    return float(m[0])


def generate_staggered_trace(path, shard_bursts, stripe_bursts=1):
    """Generate staggered 8 KiB open-row BG-interleaved trace matching exact shard_bursts."""
    shard_banks = [BANKS_SHARD0, BANKS_SHARD1]
    observed = {}
    with path.open("w") as f:
        for shard, nbursts in enumerate(shard_bursts):
            assigned = shard_banks[shard]
            bc = len(assigned)
            # Stagger each bank's starting row offset by ROW / 4 = 2048 B (32 bursts)
            cursors = [(slot * (ROW // bc)) for slot in range(bc)]
            for i in range(nbursts):
                slot = (i // stripe_bursts) % bc
                bank = assigned[slot]
                bank_offset = cursors[slot]
                cursors[slot] += BURST
                assert bank_offset < ROW * ROWS_PER_BANK
                addr = bank * ROW * ROWS_PER_BANK + bank_offset
                assert addr not in observed
                observed[addr] = (shard, bank)
                f.write(f"{shard} {bank} {addr}\n")
    assert len(observed) == sum(shard_bursts)
    return len(observed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for sc in SCHEMES:
        # Verify warm/cold/burst math matches kv-quant/run_ramulator_quant.py identically
        sink_bytes = sc["sink_fp16"] * 768 * LAYERS
        rem_sram = CACHE_BYTES - sink_bytes
        warm_quant = min(PAST - sc["sink_fp16"], rem_sram // (LAYERS * sc["bytes_per_token"]))
        warm_total = sc["sink_fp16"] + warm_quant
        assert warm_total == sc["expected_warm"], (warm_total, sc["expected_warm"])
        shard_bursts = []
        for shard in (0, 1):
            first = PAST * shard // 2
            past = PAST * (shard + 1) // 2
            pin = warm_total * (shard + 1) // 2 - warm_total * shard // 2
            cold_tokens = past - first - pin
            cold_bytes = ceildiv(cold_tokens * sc["bytes_per_token"], BURST) * BURST
            shard_bursts.append(cold_bytes // BURST)
        assert shard_bursts == sc["expected_shard_bursts"], (shard_bursts, sc["expected_shard_bursts"])

        # Shared 4 GB/s (8 B/cycle @ 500 MHz) host ingress cycles: 2 * Q (1,152 B) + append_bursts * 64 B
        ingress_500 = ceildiv(2 * Q_BYTES + sc["append_bursts"] * BURST, 8)
        # Causal DRAM cycle trigger: strictly after ingress_500 * 2.0 ns finishes (tCK = 1.25 ns)
        causal_dram_trigger = math.ceil((ingress_500 * 2.0) / 1.25)
        if causal_dram_trigger * 1.25 <= ingress_500 * 2.0:
            causal_dram_trigger += 1

        # Generate w8 (staggered_row8k_64B + shared_pool) and w16 (staggered_row8k_64B & 256B + shared_pool)
        # under causal Q-ingress prefetch + Bank-15 append overlap
        variants = [
            (f"{sc['scheme_id']}_w8_staggered64B_overlap", 8, 1, f"overlap_at:{causal_dram_trigger}", "shared_pool", 15, True),
            (f"{sc['scheme_id']}_w16_staggered64B_overlap", 16, 1, f"overlap_at:{causal_dram_trigger}", "shared_pool", 15, True),
            (f"{sc['scheme_id']}_w16_staggered256B_overlap", 16, 4, f"overlap_at:{causal_dram_trigger}", "shared_pool", 15, True),
            (f"{sc['scheme_id']}_w8_staggered64B_serial", 8, 1, "serial_before", "shared_pool", 13, False),
        ]

        for name, window, stripe_b, amode, imode, abank, overlap_ingress in variants:
            vdir = args.out_dir / name
            vdir.mkdir(parents=True, exist_ok=True)
            trace = vdir / "trace.txt"
            dram_csv = vdir / "dram.csv"
            dram_stats = vdir / "dram_stats.yaml"
            dram_json = vdir / "dram.json"

            total_bursts = generate_staggered_trace(trace, shard_bursts, stripe_bursts=stripe_b)
            res = subprocess.run([
                str(args.replay), str(args.config), str(trace),
                "2", str(window), str(dram_csv), str(dram_stats),
                amode, imode, str(sc["append_bursts"]), str(abank),
            ], capture_output=True, text=True, check=True)
            status = json.loads(res.stdout.splitlines()[-1])
            assert status["completed_reads"] == total_bursts
            dram_json.write_text(json.dumps(status, indent=2) + "\n")

            row_hits = int(parse_stat(dram_stats, "read_row_hits"))
            row_misses = int(parse_stat(dram_stats, "read_row_misses"))
            row_conflicts = int(parse_stat(dram_stats, "read_row_conflicts"))
            elapsed_dram = status["elapsed_cycles"]
            last_read_dram = status["last_read_cycle"]
            append_dram = status["append_done_cycle"]
            gbps = (total_bursts * BURST) / (elapsed_dram * status["clock_ns"])
            base_500 = 0 if overlap_ingress else ingress_500
            last_cold_500 = base_500 + (last_read_dram * 5 + 7) // 8
            append_done_500 = base_500 + (append_dram * 5 + 7) // 8
            start_500 = ingress_500 if overlap_ingress else append_done_500

            rec = dict(
                name=name,
                scheme_id=sc["scheme_id"],
                desc=sc["desc"],
                bytes_per_token=sc["bytes_per_token"],
                sink_fp16=sc["sink_fp16"],
                warm_tokens=warm_total,
                cold_tokens=PAST - warm_total,
                shard_bursts=shard_bursts,
                total_bursts=total_bursts,
                append_bursts=sc["append_bursts"],
                window=window,
                stripe_bytes=stripe_b * BURST,
                append_mode=amode,
                issue_mode=imode,
                append_bank=abank,
                overlap_ingress=overlap_ingress,
                ingress_500mhz_cycles=ingress_500,
                causal_dram_trigger=causal_dram_trigger if overlap_ingress else None,
                start_rtl_cycle=start_500,
                append_done_rtl_cycle=append_done_500,
                last_cold_read_rtl_cycle=last_cold_500,
                dram=dict(
                    elapsed_cycles=elapsed_dram,
                    last_read_cycle=last_read_dram,
                    append_done_cycle=append_dram,
                    shard_last_cycles=status["shard_last_cycles"],
                    shard_tail_cycles=max(status["shard_last_cycles"]) - min(status["shard_last_cycles"]),
                    drain_us=round(elapsed_dram * status["clock_ns"] / 1000.0, 3),
                    effective_GBps=round(gbps, 3),
                    read_row_hits=row_hits,
                    read_row_misses=row_misses,
                    read_row_conflicts=row_conflicts,
                    peak_outstanding=status["peak_outstanding"],
                ),
                files=dict(
                    trace=str(trace),
                    dram_csv=str(dram_csv),
                    dram_json=str(dram_json),
                    dram_stats=str(dram_stats),
                ),
            )
            summary.append(rec)
            print(f"{name:<44} reads={total_bursts:>5} DRAM={elapsed_dram:>6} ({gbps:6.3f} GB/s) "
                  f"start={start_500:>3} last_cold={last_cold_500:>5} app_rtl={append_done_500:>5} tail={rec['dram']['shard_tail_cycles']:>3}")

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {len(summary)} quantized trace sets to {args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
