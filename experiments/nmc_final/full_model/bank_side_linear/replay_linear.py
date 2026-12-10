"""Real Ramulator 2.1 DDR4-1600K bank-side linear weight replay for SmolLM2-135M."""
import json
import math
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPLAY_BIN = Path("/tmp/nmc-kv-bank.QpXsCp/replay")
DDR4_CFG = ROOT / "baselines/ddr4_config.json"
TMP_DIR = Path("/tmp/nmc_full_model/ramulator_linear")
OUT_DIR = ROOT / "full_model/bank_side_linear"

BANKS = (0, 4, 8, 12, 1, 5, 9, 13)
BURST = 64
PAGE = 4096
ROW = 8192
ROWS_PER_BANK = 32768
CLOCK_MHZ = 500.0

def ceildiv(a, b):
    return (a + b - 1) // b

def quant_matrix_bytes(rows, cols, scheme):
    if scheme == "w8_per_ch":
        # 1B/weight + FP16 scale per row (aligned to 64B per projection)
        raw = rows * cols
        return ceildiv(raw, BURST) * BURST
    elif scheme == "w4_g32":
        # 0.5B/weight + 2B FP16 scale per 32 weights
        groups = ceildiv(cols, 32)
        raw = rows * (cols // 2 + groups * 2)
        return ceildiv(raw, BURST) * BURST
    elif scheme == "w4_g64":
        groups = ceildiv(cols, 64)
        raw = rows * (cols // 2 + groups * 2)
        return ceildiv(raw, BURST) * BURST
    elif scheme == "w4_g128":
        groups = ceildiv(cols, 128)
        raw = rows * (cols // 2 + groups * 2)
        return ceildiv(raw, BURST) * BURST
    elif scheme == "w4_per_ch":
        raw = rows * (cols // 2 + 2)
        return ceildiv(raw, BURST) * BURST
    raise ValueError(scheme)

SHAPES = {
    "qkvo": [(576, 576), (192, 576), (192, 576), (576, 576)],
    "ffn": [(1536, 576), (1536, 576), (576, 1536)],
}

def gen_trace(total_bytes, shards, layout, path, bank_row_offset=0):
    assert total_bytes % BURST == 0
    total_bursts = total_bytes // BURST
    bank_count = len(BANKS) // shards
    observed = set()
    with path.open("w") as f:
        for shard in range(shards):
            b_start = total_bursts * shard // shards
            b_end = total_bursts * (shard + 1) // shards
            shard_bytes = (b_end - b_start) * BURST
            assigned = BANKS[shard * bank_count:(shard + 1) * bank_count]
            pages_per_bank = ceildiv(ceildiv(shard_bytes, PAGE), bank_count)
            for pos in range(0, shard_bytes, BURST):
                page, offset = divmod(pos, PAGE)
                if layout == "contiguous":
                    slot, local_page = divmod(page, pages_per_bank)
                else:
                    local_page, slot = divmod(page, bank_count)
                bank = assigned[slot]
                bank_offset = (bank_row_offset * ROW) + local_page * PAGE + offset
                assert bank_offset < ROW * ROWS_PER_BANK
                addr = bank * ROW * ROWS_PER_BANK + bank_offset
                assert addr not in observed
                observed.add(addr)
                f.write(f"{shard} {bank} {addr}\n")
    assert len(observed) == total_bursts
    return total_bursts

def stat(text, name):
    m = re.findall(rf"^\s+{name}: (\S+)\s*$", text, flags=re.M)
    return float(m[0]) if m else None

def run_case(name, total_bytes, shards, window, layout="page_interleaved"):
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    trace = TMP_DIR / f"{name}.trace"
    cb = TMP_DIR / f"{name}.csv"
    st = TMP_DIR / f"{name}.yaml"
    bursts = gen_trace(total_bytes, shards, layout, trace)
    res = subprocess.run(
        [str(REPLAY_BIN), str(DDR4_CFG), str(trace), str(shards), str(window), str(cb), str(st)],
        capture_output=True, text=True, check=True,
    )
    meta = json.loads(res.stdout.strip().splitlines()[-1])
    stats_text = st.read_text()
    drain_ns = meta["elapsed_cycles"] * meta["clock_ns"]
    eff_gbps = total_bytes / drain_ns  # B/ns == GB/s
    cycles_500mhz = int(round(drain_ns * (CLOCK_MHZ / 1000.0)))
    return {
        "name": name,
        "bytes": total_bytes,
        "bursts": bursts,
        "shards": shards,
        "window": window,
        "layout": layout,
        "dram_cycles": meta["elapsed_cycles"],
        "clock_ns": meta["clock_ns"],
        "drain_ns": round(drain_ns, 2),
        "drain_us": round(drain_ns / 1000.0, 3),
        "cycles_at_500mhz": cycles_500mhz,
        "effective_gbps": round(eff_gbps, 4),
        "peak_pct": round(100.0 * eff_gbps / 12.8, 2),
        "row_hits": int(stat(stats_text, "read_row_hits") or 0),
        "row_misses": int(stat(stats_text, "read_row_misses") or 0),
        "row_conflicts": int(stat(stats_text, "read_row_conflicts") or 0),
    }

def main():
    results = []
    for scheme in ("w8_per_ch", "w4_g32", "w4_g64", "w4_g128", "w4_per_ch"):
        qkvo_b = sum(quant_matrix_bytes(r, c, scheme) for r, c in SHAPES["qkvo"])
        ffn_b = sum(quant_matrix_bytes(r, c, scheme) for r, c in SHAPES["ffn"])
        for op, nbytes in (("qkvo", qkvo_b), ("ffn", ffn_b)):
            for shards, window in ((2, 8), (2, 32), (4, 32)):
                case_name = f"{scheme}_{op}_s{shards}_w{window}"
                rec = run_case(case_name, nbytes, shards, window)
                rec["scheme"] = scheme
                rec["operator"] = op
                rec["ms_30L_dram_only"] = round(rec["drain_us"] * 30.0 / 1000.0, 3)
                results.append(rec)
                print(f"{case_name:28s}: {nbytes:9d} B | {rec['drain_us']:7.2f} us/L ({rec['ms_30L_dram_only']:5.2f} ms/30L) | {rec['effective_gbps']:6.3f} GB/s ({rec['peak_pct']:5.2f}% peak) | hits={rec['row_hits']} conf={rec['row_conflicts']}")

    out_path = OUT_DIR / "ramulator_linear_results.json"
    out_path.write_text(json.dumps({"ddr4_config": str(DDR4_CFG), "replay_bin": str(REPLAY_BIN), "cases": results}, indent=2) + "\n")
    print("Saved", out_path)

if __name__ == "__main__":
    main()
