"""Combine Ramulator DDR4-1600K linear replays, real 30L accuracy, DRAM footprint, and fair E2E comparisons."""
import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[2] / "full_model/bank_side_linear"
ram = json.loads((OUT_DIR / "ramulator_linear_results.json").read_text())
acc = json.loads((OUT_DIR / "weight_quant_accuracy.json").read_text())

LAYERS = 30
CLOCK_MHZ = 500.0
MS_PER_CYCLE = 1.0 / (CLOCK_MHZ * 1000.0)
HOST_LINK_GBPS = 4.0
DRAM_BUDGET_MIB = 256.0
W_LM_HEAD_W8_MIB = (49152 * 576) / (1024**2)  # 27.00 MiB

# Verified non-weight exposed FFN cycles per layer under ping-pong (NMC_ffn_stream_20261207):
# total non-weight 80,951 - 37,032 hidden = 43,919 cycles/L FFN; 1/3 for QKV/O = 14,640 cycles/L
FFN_EXPOSED_NONWEIGHT_MS_30L = 43919 * MS_PER_CYCLE * LAYERS      # 2.635 ms
QKVO_EXPOSED_NONWEIGHT_MS_30L = 14640 * MS_PER_CYCLE * LAYERS     # 0.878 ms
LINEAR_EXPOSED_NONWEIGHT_MS_30L = FFN_EXPOSED_NONWEIGHT_MS_30L + QKVO_EXPOSED_NONWEIGHT_MS_30L  # 3.514 ms

# Verified 4K & 8K Attention anchors (30L ms)
ATTN_4K_FP16_CENTRAL_MS = 21.660  # verified timing.csv
ATTN_4K_FP16_NMC_MS = 7.621       # verified reciprocal/results.json (127,011 cyc/L)
ATTN_8K_FP16_CENTRAL_MS = 45.253
ATTN_8K_FP16_NMC_MS = 15.423

# KV footprints (30L MiB, including +12 B/tok FP16 per-head scales for INT8 KV = 396 B/tok)
KV_4K_FP16_MIB = (LAYERS * 4096 * 768) / (1024**2)   # 90.00 MiB
KV_8K_FP16_MIB = (LAYERS * 8192 * 768) / (1024**2)   # 180.00 MiB
KV_4K_INT8_MIB = (LAYERS * 4096 * 396) / (1024**2)   # 46.41 MiB (384B data + 12B scales)
KV_8K_INT8_MIB = (LAYERS * 8192 * 396) / (1024**2)   # 92.81 MiB

def get_ram(scheme, op, shards=2, window=32):
    for c in ram["cases"]:
        if c["scheme"] == scheme and c["operator"] == op and c["shards"] == shards and c["window"] == window:
            return c
    raise KeyError((scheme, op, shards, window))

# Map accuracy scheme -> ramulator byte-equivalent scheme
SCHEME_MAP = [
    ("w8_per_ch", "w8_per_ch", "W8 per-channel (lossless)"),
    ("w4_asym_g64", "w4_g32", "W4 asym g64 (FP16 scale+zp = 0.5625 B/w)"),
    ("w4_sym_g32", "w4_g32", "W4 sym g32 (FP16 scale = 0.5625 B/w)"),
    ("w4_sym_g64", "w4_g64", "W4 sym g64 (FP16 scale = 0.53125 B/w)"),
    ("w4_sym_g128", "w4_g128", "W4 sym g128 (FP16 scale = 0.517 B/w)"),
]

e2e_rows = []
for acc_name, ram_name, desc in SCHEME_MAP:
    rq_w8 = get_ram(ram_name, "qkvo", 2, 8)
    rf_w8 = get_ram(ram_name, "ffn", 2, 8)
    rq_w32 = get_ram(ram_name, "qkvo", 2, 32)
    rf_w32 = get_ram(ram_name, "ffn", 2, 32)
    rq_s4 = get_ram(ram_name, "qkvo", 4, 32)
    rf_s4 = get_ram(ram_name, "ffn", 4, 32)

    linear_bytes_layer = rq_w32["bytes"] + rf_w32["bytes"]
    linear_mib_30L = (linear_bytes_layer * LAYERS) / (1024**2)

    # Centralized linear at 4 GB/s (ideal streaming DMA)
    cent_linear_ms = (linear_bytes_layer * LAYERS) / (HOST_LINK_GBPS * 1e9) * 1000.0
    # Bank-side NMC linear (2-shard w32 Ramulator DRAM + verified exposed non-weight)
    nmc_dram_only_ms = rq_w32["ms_30L_dram_only"] + rf_w32["ms_30L_dram_only"]
    nmc_linear_total_ms = nmc_dram_only_ms + LINEAR_EXPOSED_NONWEIGHT_MS_30L

    # 4K 30L Transformer Block (with verified FP16 KV attention)
    cent_4k_w8fp16 = 26.604 + ATTN_4K_FP16_CENTRAL_MS  # 48.264 ms
    cent_4k_same_prec = cent_linear_ms + ATTN_4K_FP16_CENTRAL_MS
    nmc_4k_block_dram_only = nmc_dram_only_ms + ATTN_4K_FP16_NMC_MS
    nmc_4k_block_realistic = nmc_linear_total_ms + ATTN_4K_FP16_NMC_MS

    # Footprint checks
    fp_4k_fp16 = round(linear_mib_30L + KV_4K_FP16_MIB, 2)
    fp_4k_fp16_lm = round(fp_4k_fp16 + W_LM_HEAD_W8_MIB, 2)
    fp_8k_fp16 = round(linear_mib_30L + KV_8K_FP16_MIB, 2)
    fp_8k_int8 = round(linear_mib_30L + KV_8K_INT8_MIB, 2)

    a = acc["schemes"][acc_name]["summary"]
    e2e_rows.append({
        "scheme": acc_name,
        "description": desc,
        "linear_bytes_per_layer": linear_bytes_layer,
        "linear_mib_30L": round(linear_mib_30L, 2),
        "ramulator_2s_w8_ffn_gbps": rf_w8["effective_gbps"],
        "ramulator_2s_w32_ffn_gbps": rf_w32["effective_gbps"],
        "ramulator_4s_w32_ffn_gbps": rf_s4["effective_gbps"],
        "ramulator_2s_w32_qkvo_ms_30L": rq_w32["ms_30L_dram_only"],
        "ramulator_2s_w32_ffn_ms_30L": rf_w32["ms_30L_dram_only"],
        "nmc_linear_dram_only_ms_30L": round(nmc_dram_only_ms, 3),
        "nmc_linear_with_nonweight_ms_30L": round(nmc_linear_total_ms, 3),
        "central_same_prec_linear_ms_30L": round(cent_linear_ms, 3),
        "linear_speedup_dram_only": round(cent_linear_ms / nmc_dram_only_ms, 2),
        "linear_speedup_with_nonweight": round(cent_linear_ms / nmc_linear_total_ms, 2),
        "e2e_4k_block_nmc_ms": round(nmc_4k_block_realistic, 3),
        "e2e_4k_block_nmc_dram_floor_ms": round(nmc_4k_block_dram_only, 3),
        "e2e_4k_block_central_same_prec_ms": round(cent_4k_same_prec, 3),
        "e2e_4k_speedup_vs_w8_fp16_central": round(cent_4k_w8fp16 / nmc_4k_block_realistic, 2),
        "e2e_4k_speedup_vs_same_prec_central": round(cent_4k_same_prec / nmc_4k_block_realistic, 2),
        "accuracy": {
            "ppl": a["perplexity"],
            "delta_ppl_pct": a["delta_ppl_pct"],
            "top1_match": a["top1_match_rate"],
            "mean_next_token_kl": a["mean_next_token_kl"],
        },
        "dram_footprint_mib": {
            "4k_fp16_kv": fp_4k_fp16,
            "4k_fp16_kv_fits_256mib": fp_4k_fp16 <= DRAM_BUDGET_MIB,
            "4k_fp16_kv_plus_lm_head": fp_4k_fp16_lm,
            "4k_fp16_kv_plus_lm_head_fits_256mib": fp_4k_fp16_lm <= DRAM_BUDGET_MIB,
            "8k_fp16_kv": fp_8k_fp16,
            "8k_fp16_kv_fits_256mib": fp_8k_fp16 <= DRAM_BUDGET_MIB,
            "8k_int8_kv_with_scales": fp_8k_int8,
            "8k_int8_kv_fits_256mib": fp_8k_int8 <= DRAM_BUDGET_MIB,
        }
    })

out = {
    "scope": "Ramulator 2.1 DDR4-1600K bank-side linear weight validation + 30L SmolLM2-135M accuracy + fair E2E decode latency",
    "fp32_reference_ppl": acc["fp32_reference"]["summary"]["perplexity"],
    "linear_exposed_nonweight_ms_30L": round(LINEAR_EXPOSED_NONWEIGHT_MS_30L, 3),
    "attn_4k_fp16_nmc_ms_30L": ATTN_4K_FP16_NMC_MS,
    "attn_4k_fp16_central_ms_30L": ATTN_4K_FP16_CENTRAL_MS,
    "summary_table": e2e_rows,
}
(OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n")
print("Wrote", OUT_DIR / "results.json")
for r in e2e_rows:
    fp = r["dram_footprint_mib"]
    print(
        f"{r['scheme']:12s} | {r['linear_mib_30L']:6.2f} MiB | FFN {r['ramulator_2s_w32_ffn_gbps']:5.2f} GB/s | "
        f"NMC 4K={r['e2e_4k_block_nmc_ms']:5.2f} ms (floor {r['e2e_4k_block_nmc_dram_floor_ms']:5.2f}) | "
        f"vs W8-cent={r['e2e_4k_speedup_vs_w8_fp16_central']:.2f}x | vs SamePrec-cent={r['e2e_4k_speedup_vs_same_prec_central']:.2f}x | "
        f"PPL={r['accuracy']['ppl']:.4f} (+{r['accuracy']['delta_ppl_pct']:4.2f}%) top1={r['accuracy']['top1_match']} | "
        f"4K+lm={fp['4k_fp16_kv_plus_lm_head']} ({fp['4k_fp16_kv_plus_lm_head_fits_256mib']}) 8K_FP16={fp['8k_fp16_kv']} ({fp['8k_fp16_kv_fits_256mib']}) 8K_INT8={fp['8k_int8_kv_with_scales']} ({fp['8k_int8_kv_fits_256mib']})"
    )
