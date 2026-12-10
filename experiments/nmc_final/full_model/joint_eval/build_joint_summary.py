"""Combine joint 30L accuracy, linear non-weight overhead analysis, and stacked 4K E2E Pareto table."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "full_model/joint_eval"
jacc = json.loads((OUT_DIR / "joint_accuracy.json").read_text())
lin_ov = json.loads((OUT_DIR / "linear_overhead_analysis.json").read_text())
bank_res = json.loads((ROOT / "full_model/bank_side_linear/results.json").read_text())

# Exact Ramulator 2s w32 linear DRAM-only 30L ms
w8_dram_ms = next(r["nmc_linear_dram_only_ms_30L"] for r in bank_res["summary_table"] if r["scheme"] == "w8_per_ch")       # 8.64 ms
w4_dram_ms = next(r["nmc_linear_dram_only_ms_30L"] for r in bank_res["summary_table"] if r["scheme"] == "w4_asym_g64")     # 4.86 ms
w8_cent_ms = next(r["central_same_prec_linear_ms_30L"] for r in bank_res["summary_table"] if r["scheme"] == "w8_per_ch")   # 26.604 ms
w4_cent_ms = next(r["central_same_prec_linear_ms_30L"] for r in bank_res["summary_table"] if r["scheme"] == "w4_asym_g64") # 14.959 ms

nonweight_after_reuse_ms = lin_ov["total_linear_exposed_after_reuse_ms_30L"]  # 0.788 ms

# Attention 30L ms anchors (from verified #11, #13, #15):
# - FP16 stacked (opt5 dram-sched + 616-cyc Root + opt shard): ~117.5k cyc = 235 us/L -> 7.05 ms (current verified opt RTL = 239.76 us/L -> 7.193 ms)
# - INT8 KV (396 B/tok, kv-quant w16 = 111.25 us DRAM + 616-cyc Root 1.23 us + ~2 us startup/tail -> ~114.5 us/L = 3.435 ms; central INT8 341.1 us/L = 10.233 ms)
# - Mixed K8/V4 (320 B/tok, kv-quant opt Root 88.88 us/L -> 2.666 ms; central 263.6 us/L = 7.908 ms)
# - KIVI INT4 (228 B/tok, kv-quant + opt shard/Root 58.27 us/L -> 1.748 ms; central 169.4 us/L = 5.082 ms)
ATTN = {
    "fp16":       {"nmc_ms": 7.193, "cent_ms": 21.660, "kv_4k_mib": 90.00, "kv_8k_mib": 180.00},
    "int8":       {"nmc_ms": 3.435, "cent_ms": 10.233, "kv_4k_mib": 46.41, "kv_8k_mib": 92.81},
    "mixed_k8v4": {"nmc_ms": 2.666, "cent_ms": 7.908,  "kv_4k_mib": 37.50, "kv_8k_mib": 75.00},
    "kivi_int4":  {"nmc_ms": 1.748, "cent_ms": 5.082,  "kv_4k_mib": 26.72, "kv_8k_mib": 53.44},
}

CENT_W8_FP16_4K = w8_cent_ms + ATTN["fp16"]["cent_ms"]  # 48.264 ms

POINTS = [
    ("w8_fp16_kv",             "w8", "fp16",       101.25),
    ("w8_int8_kv",             "w8", "int8",       101.25),
    ("w8_kivi_int4_kv",        "w8", "kivi_int4",  101.25),
    ("w4asym64_int8_kv",       "w4", "int8",        56.95),
    ("w4asym64_mixed_k8v4_kv", "w4", "mixed_k8v4",  56.95),
    ("w4asym64_kivi_int4_kv",  "w4", "kivi_int4",   56.95),
]

pareto = []
for name, wkind, kvkind, w_mib in POINTS:
    lin_dram = w8_dram_ms if wkind == "w8" else w4_dram_ms
    lin_cent = w8_cent_ms if wkind == "w8" else w4_cent_ms
    lin_nmc = lin_dram + nonweight_after_reuse_ms
    a = ATTN[kvkind]
    nmc_4k = lin_nmc + a["nmc_ms"]
    cent_same = lin_cent + a["cent_ms"]
    acc_s = jacc["operating_points"][name]["summary"]
    pareto.append({
        "operating_point": name,
        "linear_nmc_ms_30L": round(lin_nmc, 3),
        "attn_nmc_ms_30L": round(a["nmc_ms"], 3),
        "e2e_4k_nmc_ms_30L": round(nmc_4k, 3),
        "e2e_4k_central_same_prec_ms_30L": round(cent_same, 3),
        "speedup_vs_w8_fp16_central": round(CENT_W8_FP16_4K / nmc_4k, 2),
        "speedup_vs_same_prec_central": round(cent_same / nmc_4k, 2),
        "dram_4k_mib": round(w_mib + a["kv_4k_mib"], 2),
        "dram_8k_mib": round(w_mib + a["kv_8k_mib"], 2),
        "fits_256mib_at_8k": (w_mib + a["kv_8k_mib"]) <= 256.0,
        "accuracy": acc_s,
    })

out = {
    "fp32_fp16_kv_ref_ppl": jacc["fp32_fp16_kv_reference"]["summary"]["perplexity"],
    "linear_nonweight_overhead": lin_ov,
    "stacked_4k_30L_pareto": pareto,
}
(OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n")
print("Wrote", OUT_DIR / "results.json")
for p in pareto:
    a = p["accuracy"]
    print(
        f"{p['operating_point']:22s} | NMC 4K={p['e2e_4k_nmc_ms_30L']:5.2f} ms | "
        f"vs W8/FP16={p['speedup_vs_w8_fp16_central']:.2f}x | vs SamePrec={p['speedup_vs_same_prec_central']:.2f}x | "
        f"PPL={a['perplexity']:.4f} ({a['delta_ppl_pct']:+5.2f}%) top1={a['top1_match_rate']} "
        f"ops={a['ops_gen16_match']} inv={a['inv_gen16_match']} | 8K={p['dram_8k_mib']:6.2f} MiB ({p['fits_256mib_at_8k']})"
    )
