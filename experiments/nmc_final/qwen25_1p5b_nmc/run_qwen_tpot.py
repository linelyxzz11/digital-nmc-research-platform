"""Run real Ramulator 2.1 DDR4-1600K Unified Bank-Side NMC TPOT simulations for Qwen2.5-1.5B-Instruct."""
from concurrent.futures import ThreadPoolExecutor
import json
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DDR4_CFG = REPO_ROOT / "baselines/ddr4_config.json"
TMP_DIR = Path("/tmp/nmc_qwen25_1p5b")
SIM_BIN = TMP_DIR / "qwen_tpot_sim"
OUT_DIR = Path(__file__).resolve().parent


def parse_yaml_stat(text: str, key: str):
    m = re.findall(rf"^\s+{key}:\s+(\S+)\s*$", text, flags=re.M)
    return float(m[0]) if m else 0.0


def run_case(cid: str, w_scheme: str, kv_scheme: str, lm_mode: str, ctx: int):
    stats_path = TMP_DIR / f"stats_{cid}.yaml"
    res = subprocess.run(
        [str(SIM_BIN), str(DDR4_CFG), w_scheme, kv_scheme, lm_mode, str(stats_path), str(ctx)],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(res.stdout.strip().splitlines()[-1])
    st_text = stats_path.read_text()
    hits = int(parse_yaml_stat(st_text, "read_row_hits"))
    misses = int(parse_yaml_stat(st_text, "read_row_misses"))
    conflicts = int(parse_yaml_stat(st_text, "read_row_conflicts"))
    tot = max(hits + misses + conflicts, 1)
    data["row_hit_rate_pct"] = round(100.0 * hits / tot, 2)
    data["total_read_bursts"] = hits + misses + conflicts
    data["case_id"] = cid

    # Compute exact matched 4 GB/s centralized baseline + 2ch (25.6 GB/s) / 4ch (51.2 GB/s) scaling
    b = data["bytes"]
    br = data["breakdown_ms"]
    lin_4g = b["linear_28L"] / 4.0e6
    kv_4g = (b["kv_read_28L"] + b["kv_write_28L"]) / 4.0e6
    lm_4g = b["lm_head"] / 4.0e6
    cent_block_4g = lin_4g + kv_4g + br["host_ops"]
    cent_full_4g = cent_block_4g + lm_4g + 0.076  # host argmax + norm
    data["same_prec_central_4g_ms"] = {
        "block_28L_ms": round(cent_block_4g, 3),
        "full_tpot_ms": round(cent_full_4g, 3),
        "speedup_full_vs_same_prec_4g": round(cent_full_4g / data["full_tpot_ms"], 2),
    }

    # Exact DRAM footprint (MiB, tied embeddings)
    lin_mib = b["linear_28L"] / (1024**2)
    kv_per_tok = 1024 if kv_scheme == "fp16" else (520 if kv_scheme == "int8" else 304)
    kv_mib = (28 * ctx * kv_per_tok) / (1024**2)
    lm_mib = b["lm_head"] / (1024**2)
    data["dram_footprint_mib"] = {
        "linear_28L_mib": round(lin_mib, 2),
        "kv_mib": round(kv_mib, 2),
        "lm_head_mib": round(lm_mib, 2),
        "total_tied_mib": round(lin_mib + kv_mib + lm_mib, 2),
        "total_tied_gib": round((lin_mib + kv_mib + lm_mib) / 1024.0, 3),
    }
    return data


def main():
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    cases = [
        ("4k_w8_fp16_bank_lmw8",        "w8",     "fp16",  "bank_w8",    4096),
        ("4k_w8_int8_bank_lmw8",        "w8",     "int8",  "bank_w8",    4096),
        ("4k_w4g32_int8_bank_lmw8",     "w4_g32", "int8",  "bank_w8",    4096),
        ("4k_w4g32_kivi4_bank_lmw8",    "w4_g32", "kivi4", "bank_w8",    4096),
        ("4k_w4g32_kivi4_bank_lmw4g32", "w4_g32", "kivi4", "bank_w4g32", 4096),
        ("4k_w4g64_kivi4_bank_lmw4g64", "w4_g64", "kivi4", "bank_w4g64", 4096),
        ("8k_w4g32_kivi4_bank_lmw8",    "w4_g32", "kivi4", "bank_w8",    8192),
    ]
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(lambda c: run_case(*c), cases))

    # Reference 4K W8 + FP16 KV centralized 4 GB/s
    ref_4k_4g = results[0]["same_prec_central_4g_ms"]["full_tpot_ms"]
    for r in results:
        if r["ctx"] == 4096:
            r["speedup_vs_w8_fp16_4g"] = round(ref_4k_4g / r["full_tpot_ms"], 2)

    out = {"model": "Qwen/Qwen2.5-1.5B-Instruct", "ref_4k_w8_fp16_4g_ms": ref_4k_4g, "cases": {r["case_id"]: r for r in results}}
    (OUT_DIR / "tpot_results.json").write_text(json.dumps(out, indent=2))
    print(f"Ref 4K W8+FP16 4 GB/s Centralized Full TPOT: {ref_4k_4g:.2f} ms ({1000/ref_4k_4g:.2f} tok/s)")
    for r in results:
        sp = r.get("speedup_vs_w8_fp16_4g", "-")
        print(f"{r['case_id']:30s} | Block={r['block_28L_ms']:7.2f} ms | LM={r['lm_head_ms']:5.2f} ms | "
              f"Full={r['full_tpot_ms']:7.2f} ms ({r['tok_per_sec']:5.2f} tok/s) | "
              f"vsRef={sp}x | vsSame4G={r['same_prec_central_4g_ms']['speedup_full_vs_same_prec_4g']}x | "
              f"RowHit={r['row_hit_rate_pct']}% | DRAM={r['dram_footprint_mib']['total_tied_gib']} GiB")


if __name__ == "__main__":
    main()
