"""Driver for Dependency-Accurate Single-Timeline 30-Layer + lm_head Ramulator 2.1 TPOT Simulator.

Runs real continuous 30-layer + lm_head DDR4-1600K Ramulator 2.1 simulations across:
  - W8 + INT8 KV
  - Shared-AWQ W4-g32 + INT8 KV
  - Shared-AWQ W4-g32 + KIVI4 KV
with bank-side W8/W4 lm_head and 4 GB/s host-link W8/W4 lm_head, plus matched same-precision
centralized baselines at 4 GB/s, 8 GB/s, and 12.8 GB/s direct link.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DDR4_CFG = ROOT / "baselines/ddr4_config.json"
SIM_BIN = Path("/tmp/nmc_b3_tpot/tpot_sim")
TMP_DIR = Path("/tmp/nmc_b3_tpot")
OUT_DIR = ROOT / "b3_packed_tpot"

LAYERS = 30
DRAM_BUDGET_MIB = 256.0
TOTAL_MACS = 128
CLOCK_MHZ = 500.0


def parse_yaml_stat(text: str, key: str):
    m = re.findall(rf"^\s+{key}:\s+(\S+)\s*$", text, flags=re.M)
    return float(m[0]) if m else 0.0


def run_one_sim(case_id: str, w_scheme: str, kv_scheme: str, lm_mode: str):
    stats_path = TMP_DIR / f"stats_{case_id}.yaml"
    res = subprocess.run(
        [str(SIM_BIN), str(DDR4_CFG), w_scheme, kv_scheme, lm_mode, str(stats_path), str(LAYERS)],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(res.stdout.strip().splitlines()[-1])
    st_text = stats_path.read_text()
    hits = int(parse_yaml_stat(st_text, "read_row_hits"))
    misses = int(parse_yaml_stat(st_text, "read_row_misses"))
    conflicts = int(parse_yaml_stat(st_text, "read_row_conflicts"))
    total_reads = hits + misses + conflicts
    data["dram_stats"] = {
        "read_row_hits": hits,
        "read_row_misses": misses,
        "read_row_conflicts": conflicts,
        "row_hit_rate_pct": round(100.0 * hits / max(total_reads, 1), 2),
        "total_read_bursts": total_reads,
    }
    data["case_id"] = case_id
    return data


def compute_centralized_baseline(nmc_rec: dict, link_gbps: float):
    """Matched same-precision centralized baseline with identical quantized weights, 7.5 MiB warm KV SRAM,
    identical host ops, and identical dependency barriers, sweeping host-to-DRAM link bandwidth (4 / 8 / 12.8 GB/s).
    """
    b = nmc_rec["bytes"]
    br = nmc_rec["breakdown_ms"]
    w_scheme = nmc_rec["weight_scheme"]
    kv_scheme = nmc_rec["kv_scheme"]
    lm_mode = nmc_rec["lm_head_mode"]

    # Ideal 128-MAC compute floor (ms) for 30L linear + 30L attention + lm_head
    # Linear MACs/layer: 576*(576+192+192+576+1536+1536) + 576*1536 = 3,538,944 MACs/L
    lin_macs_30L = 30 * 3_538_944
    lin_mac_ms = (lin_macs_30L / (TOTAL_MACS * CLOCK_MHZ * 1e6)) * 1000.0  # 1.659 ms
    # Attention MACs/layer at 4097 tokens: 2 * 4097 * 9 * 64 = 4,719,744 MACs/L -> 30L = 2.212 ms
    attn_mac_ms = 30 * (2 * 4097 * 9 * 64 / (TOTAL_MACS * CLOCK_MHZ * 1e6)) * 1000.0  # 2.212 ms
    # lm_head MACs: 49,152 * 576 = 28,311,552 MACs -> 0.442 ms
    lm_mac_ms = (49152 * 576 / (TOTAL_MACS * CLOCK_MHZ * 1e6)) * 1000.0

    # Real Ramulator DRAM drain time from the NMC run (exact same DDR4-1600K channel!)
    lin_dram_ms = br["qkv_dram_30L"] + br["o_dram_30L"] + br["gateup_dram_30L"] + br["down_dram_30L"]
    lin_link_ms = (b["linear_30L_read"] / (link_gbps * 1e9)) * 1000.0
    cent_linear_ms = max(lin_dram_ms, lin_link_ms, lin_mac_ms)

    # Attention: cold KV bytes over link vs DRAM vs 128-MAC compute + Root/reduction
    kv_dram_ms = br["attn_30L"]
    kv_link_ms = ((b["kv_30L_read"] + b["kv_30L_write"]) / (link_gbps * 1e9)) * 1000.0
    cent_attn_ms = max(kv_dram_ms, kv_link_ms, attn_mac_ms)

    # Host ops (RMSNorm, RoPE, KV quant, Residual, SwiGLU) — identical on centralized host
    # Note: centralized host avoids bank-side activation broadcast & output readback tails!
    host_ops_30L_ms = br["rmsnorm_30L"] + br["rope_kvquant_30L"] + br["residual_30L"] + br["swiglu_30L"]
    cent_block_30L_ms = cent_linear_ms + cent_attn_ms + host_ops_30L_ms

    # lm_head + embed + final_norm + argmax
    lm_dram_ms = (b["lm_head_read"] / (12.32 * 1e9)) * 1000.0  # measured DDR4-1600K effective rate for lm_head
    lm_link_ms = (b["lm_head_read"] / (link_gbps * 1e9)) * 1000.0
    cent_lm_ms = max(lm_dram_ms, lm_link_ms, lm_mac_ms)
    cent_argmax_ms = 12288 * 2.0 / 1e6  # 0.0246 ms (host argmax over 49,152 logits)
    cent_embed_ms = max(br["embed"], (b["embed_read"] / (link_gbps * 1e9)) * 1000.0)
    cent_final_norm_ms = 320 * 2.0 / 1e6

    cent_full_tpot_ms = cent_block_30L_ms + cent_embed_ms + cent_final_norm_ms + cent_lm_ms + cent_argmax_ms
    return {
        "link_gbps": link_gbps,
        "linear_30L_ms": round(cent_linear_ms, 4),
        "attn_30L_ms": round(cent_attn_ms, 4),
        "host_ops_30L_ms": round(host_ops_30L_ms, 4),
        "block_30L_ms": round(cent_block_30L_ms, 4),
        "lm_head_ms": round(cent_lm_ms, 4),
        "full_token_tpot_ms": round(cent_full_tpot_ms, 4),
    }


def capacity_mib(w_scheme: str, kv_scheme: str, lm_mode: str):
    w_mib = (30 * 3_549_312) / 1024**2 if w_scheme == "w8" else (30 * 2_211_840) / 1024**2
    kv_4k = (30 * 4096 * 396) / 1024**2 if kv_scheme == "int8" else (30 * 4096 * 228) / 1024**2
    kv_8k = kv_4k * 2.0
    lm_is_w4 = lm_mode in ("bank_w4", "host_w4")
    lm_mib = (49152 * 360) / 1024**2 if lm_is_w4 else (49152 * 578) / 1024**2
    fp16_embed_mib = (49152 * 576 * 2) / 1024**2  # 54.0 MiB if untied
    return {
        "linear_30L_mib": round(w_mib, 2),
        "kv_4k_mib": round(kv_4k, 2),
        "kv_8k_mib": round(kv_8k, 2),
        "lm_head_mib": round(lm_mib, 2),
        "total_4k_tied_mib": round(w_mib + kv_4k + lm_mib, 2),
        "total_8k_tied_mib": round(w_mib + kv_8k + lm_mib, 2),
        "total_4k_untied_fp16_embed_mib": round(w_mib + kv_4k + lm_mib + fp16_embed_mib, 2),
        "fits_256mib_4k_tied": (w_mib + kv_4k + lm_mib) <= DRAM_BUDGET_MIB,
        "fits_256mib_8k_tied": (w_mib + kv_8k + lm_mib) <= DRAM_BUDGET_MIB,
        "fits_256mib_4k_untied": (w_mib + kv_4k + lm_mib + fp16_embed_mib) <= DRAM_BUDGET_MIB,
    }


def main():
    t0 = time.time()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cases = [
        ("w8_int8_bank_lmw8",       "w8",     "int8",  "bank_w8"),
        ("w8_int8_host_lmw8",       "w8",     "int8",  "host_w8"),
        ("w4g32_int8_bank_lmw8",    "w4_g32", "int8",  "bank_w8"),
        ("w4g32_int8_bank_lmw4",    "w4_g32", "int8",  "bank_w4"),
        ("w4g32_int8_host_lmw8",    "w4_g32", "int8",  "host_w8"),
        ("w4g32_int8_host_lmw4",    "w4_g32", "int8",  "host_w4"),
        ("w4g32_kivi4_bank_lmw8",   "w4_g32", "kivi4", "bank_w8"),
        ("w4g32_kivi4_bank_lmw4",   "w4_g32", "kivi4", "bank_w4"),
        ("w4g32_kivi4_host_lmw8",   "w4_g32", "kivi4", "host_w8"),
        ("w4g32_kivi4_host_lmw4",   "w4_g32", "kivi4", "host_w4"),
    ]

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_one_sim, cid, ws, ks, lm) for cid, ws, ks, lm in cases]
        sim_results = [f.result() for f in futs]

    # Reference W8 + FP16 KV centralized 4 GB/s (exact W8+scales 30L + FP16 KV 4K + host ops + W8 lm_head)
    ref_w8_lin_4g = (30 * 3_549_312 / 4e9) * 1000.0  # 26.620 ms
    ref_fp16_kv_4g = 21.660  # verified FP16 centralized attention
    ref_host_ops_30L = sim_results[0]["breakdown_ms"]["rmsnorm_30L"] + sim_results[0]["breakdown_ms"]["rope_kvquant_30L"] + sim_results[0]["breakdown_ms"]["residual_30L"] + sim_results[0]["breakdown_ms"]["swiglu_30L"]
    ref_w8_fp16_block_30L_ms = round(ref_w8_lin_4g + ref_fp16_kv_4g + ref_host_ops_30L, 4)
    ref_w8_lm_4g = (49152 * 578 / 4e9) * 1000.0 + 0.0254  # 7.128 ms
    ref_w8_fp16_full_tpot_ms = round(ref_w8_fp16_block_30L_ms + ref_w8_lm_4g, 4)

    enriched = {}
    for rec in sim_results:
        cid = rec["case_id"]
        cent_4g = compute_centralized_baseline(rec, 4.0)
        cent_8g = compute_centralized_baseline(rec, 8.0)
        cent_12p8g = compute_centralized_baseline(rec, 12.8)
        cap = capacity_mib(rec["weight_scheme"], rec["kv_scheme"], rec["lm_head_mode"])

        rec["capacity"] = cap
        rec["baselines"] = {
            "same_prec_central_4gbps": cent_4g,
            "direct_link_8gbps": cent_8g,
            "direct_link_12p8gbps": cent_12p8g,
        }
        rec["speedups"] = {
            "block_30L_vs_w8_fp16_4gbps": round(ref_w8_fp16_block_30L_ms / rec["block_30L_ms"], 2),
            "block_30L_vs_same_prec_4gbps": round(cent_4g["block_30L_ms"] / rec["block_30L_ms"], 2),
            "block_30L_vs_direct_8gbps": round(cent_8g["block_30L_ms"] / rec["block_30L_ms"], 2),
            "block_30L_vs_direct_12p8gbps": round(cent_12p8g["block_30L_ms"] / rec["block_30L_ms"], 2),
            "full_tpot_vs_w8_fp16_4gbps": round(ref_w8_fp16_full_tpot_ms / rec["full_token_tpot_ms"], 2),
            "full_tpot_vs_same_prec_4gbps": round(cent_4g["full_token_tpot_ms"] / rec["full_token_tpot_ms"], 2),
            "full_tpot_vs_direct_8gbps": round(cent_8g["full_token_tpot_ms"] / rec["full_token_tpot_ms"], 2),
            "full_tpot_vs_direct_12p8gbps": round(cent_12p8g["full_token_tpot_ms"] / rec["full_token_tpot_ms"], 2),
        }
        enriched[cid] = rec
        sp = rec["speedups"]
        print(
            f"{cid:24s} | 30L={rec['block_30L_ms']:6.3f} ms ({sp['block_30L_vs_same_prec_4gbps']:.2f}x 4G / {sp['block_30L_vs_direct_12p8gbps']:.2f}x 12.8G) | "
            f"TPOT={rec['full_token_tpot_ms']:6.3f} ms ({sp['full_tpot_vs_w8_fp16_4gbps']:.2f}x W8FP16 / {sp['full_tpot_vs_same_prec_4gbps']:.2f}x 4G / {sp['full_tpot_vs_direct_12p8gbps']:.2f}x 12.8G) | "
            f"hit={rec['dram_stats']['row_hit_rate_pct']:5.2f}% | 4K={cap['total_4k_tied_mib']:6.2f} MiB"
        )

    out = {
        "ddr4_config": str(DDR4_CFG),
        "simulator_bin": str(SIM_BIN),
        "context_length": 4096,
        "layers": LAYERS,
        "w8_fp16_4gbps_reference": {
            "block_30L_ms": ref_w8_fp16_block_30L_ms,
            "full_token_tpot_ms": ref_w8_fp16_full_tpot_ms,
        },
        "cases": enriched,
    }
    out_path = OUT_DIR / "tpot_sim_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
