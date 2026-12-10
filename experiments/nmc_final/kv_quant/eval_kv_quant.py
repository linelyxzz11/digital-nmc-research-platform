"""Evaluate in-memory KV quantization schemes on pinned SmolLM2-135M-Instruct (4K context)."""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.llama import modeling_llama

# Reuse exact prompt generator and FP64 oracle from NMC_kv_attention_20261207
SW_DIR = Path(__file__).resolve().parents[1] / "baselines/kv_attention_sw"
sys.path.insert(0, str(SW_DIR))
from benchmark import REVISION, context_ids, dense_reference, operands  # noqa: E402

CACHE_BYTES = 15 * 2**19  # 7.5 MiB warm KV SRAM across 30 layers
LAYERS = 30
KV_HEADS = 3
Q_HEADS = 9
HEAD_DIM = 64
PAST = 4096


def quant_sym_per_token(x, bits):
    """Symmetric per-token per-head quantization. x shape: (H_kv, T, D)."""
    qmax = (1 << (bits - 1)) - 1
    amax = np.max(np.abs(x), axis=-1, keepdims=True)
    scale = np.maximum((amax / qmax).astype(np.float16).astype(np.float32), 1e-6)
    q = np.clip(np.rint(x / scale), -qmax, qmax)
    return q * scale


def quant_asym_per_token(x, bits, group_size=64):
    """Asymmetric per-token per-group quantization. x shape: (H_kv, T, D)."""
    H, T, D = x.shape
    assert D % group_size == 0
    xg = x.reshape(H, T, D // group_size, group_size)
    qmax = (1 << bits) - 1
    xmin = np.min(xg, axis=-1, keepdims=True)
    xmax = np.max(xg, axis=-1, keepdims=True)
    scale = np.maximum(((xmax - xmin) / qmax).astype(np.float16).astype(np.float32), 1e-6)
    zp = xmin.astype(np.float16).astype(np.float32)
    q = np.clip(np.rint((xg - zp) / scale), 0, qmax)
    return (q * scale + zp).reshape(H, T, D)


def quant_sym_per_channel_tile(x, bits, tile=64):
    """KIVI-style per-channel symmetric quantization over token tiles. x shape: (H_kv, T, D)."""
    H, T, D = x.shape
    qmax = (1 << (bits - 1)) - 1
    out = np.empty_like(x)
    for start in range(0, T, tile):
        end = min(start + tile, T)
        blk = x[:, start:end, :]
        amax = np.max(np.abs(blk), axis=1, keepdims=True)  # (H, 1, D)
        scale = np.maximum((amax / qmax).astype(np.float16).astype(np.float32), 1e-6)
        q = np.clip(np.rint(blk / scale), -qmax, qmax)
        out[:, start:end, :] = q * scale
    return out


def quant_asym_per_channel_tile(x, bits, tile=64):
    """KIVI-style per-channel asymmetric quantization over token tiles. x shape: (H_kv, T, D)."""
    H, T, D = x.shape
    qmax = (1 << bits) - 1
    out = np.empty_like(x)
    for start in range(0, T, tile):
        end = min(start + tile, T)
        blk = x[:, start:end, :]
        xmin = np.min(blk, axis=1, keepdims=True)
        xmax = np.max(blk, axis=1, keepdims=True)
        scale = np.maximum(((xmax - xmin) / qmax).astype(np.float16).astype(np.float32), 1e-6)
        zp = xmin.astype(np.float16).astype(np.float32)
        q = np.clip(np.rint((blk - zp) / scale), 0, qmax)
        out[:, start:end, :] = q * scale + zp
    return out


def quant_sym_po2_per_token(x, bits):
    """Symmetric per-token per-head quantization with power-of-2 (E8M0) scale (shift-only dequant)."""
    qmax = (1 << (bits - 1)) - 1
    amax = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True), 1e-12)
    exp = np.ceil(np.log2(amax / qmax))
    scale = np.exp2(exp).astype(np.float32)
    q = np.clip(np.rint(x / scale), -qmax, qmax)
    return q * scale


def quant_fp8_e4m3_per_token(x):
    """Simulated FP8 E4M3 (max 448, 3 mantissa bits, bias 7) with FP16 per-token-per-head scale."""
    amax = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True), 1e-12)
    scale = (amax / 448.0).astype(np.float16).astype(np.float32)
    y = x / scale
    # Quantize y to E4M3 grid: normal exponents [-6, 8], 3 mantissa bits
    sign = np.sign(y)
    ay = np.clip(np.abs(y), 0.0, 448.0)
    # Subnormal threshold: 2^-6 = 0.015625, step 2^-9
    sub = ay < (2.0 ** -6)
    out = np.empty_like(ay)
    out[sub] = np.rint(ay[sub] * (2.0 ** 9)) * (2.0 ** -9)
    nrm = ~sub
    if np.any(nrm):
        e = np.floor(np.log2(ay[nrm]))
        m = np.rint((ay[nrm] / (2.0 ** e) - 1.0) * 8.0) / 8.0
        out[nrm] = (1.0 + m) * (2.0 ** e)
    return sign * out * scale


def apply_scheme(k, v, scheme, sink_fp16=0):
    """Quantize K and V (each shape (3, T, 64), float32 from FP16). Keep last token (newly appended) or sink_fp16 in FP16 if requested."""
    if scheme == "fp16":
        return k, v

    kq = k.copy()
    vq = v.copy()
    sl = slice(sink_fp16, None)
    ks, vs = k[:, sl, :], v[:, sl, :]

    if scheme == "int8_sym_tok":
        kq[:, sl, :] = quant_sym_per_token(ks, 8)
        vq[:, sl, :] = quant_sym_per_token(vs, 8)
    elif scheme == "int8_po2_tok":
        kq[:, sl, :] = quant_sym_po2_per_token(ks, 8)
        vq[:, sl, :] = quant_sym_po2_per_token(vs, 8)
    elif scheme == "int8_asym_tok":
        kq[:, sl, :] = quant_asym_per_token(ks, 8, group_size=64)
        vq[:, sl, :] = quant_asym_per_token(vs, 8, group_size=64)
    elif scheme == "fp8_e4m3_tok":
        kq[:, sl, :] = quant_fp8_e4m3_per_token(ks)
        vq[:, sl, :] = quant_fp8_e4m3_per_token(vs)
    elif scheme == "k8sym_v4asym_tok":
        kq[:, sl, :] = quant_sym_per_token(ks, 8)
        vq[:, sl, :] = quant_asym_per_token(vs, 4, group_size=64)
    elif scheme == "k8sym_v4asym_g32":
        kq[:, sl, :] = quant_sym_per_token(ks, 8)
        vq[:, sl, :] = quant_asym_per_token(vs, 4, group_size=32)
    elif scheme == "k4asym_tok_v4asym_tok":
        kq[:, sl, :] = quant_asym_per_token(ks, 4, group_size=64)
        vq[:, sl, :] = quant_asym_per_token(vs, 4, group_size=64)
    elif scheme == "k4asym_g32_v4asym_g32":
        kq[:, sl, :] = quant_asym_per_token(ks, 4, group_size=32)
        vq[:, sl, :] = quant_asym_per_token(vs, 4, group_size=32)
    elif scheme == "k4sym_ch64_v4asym_tok":
        kq[:, sl, :] = quant_sym_per_channel_tile(ks, 4, tile=64)
        vq[:, sl, :] = quant_asym_per_token(vs, 4, group_size=64)
    elif scheme == "k4asym_ch64_v4asym_tok":
        kq[:, sl, :] = quant_asym_per_channel_tile(ks, 4, tile=64)
        vq[:, sl, :] = quant_asym_per_token(vs, 4, group_size=64)
    elif scheme == "k4asym_ch64_v4asym_g32":
        kq[:, sl, :] = quant_asym_per_channel_tile(ks, 4, tile=64)
        vq[:, sl, :] = quant_asym_per_token(vs, 4, group_size=32)
    else:
        raise ValueError(f"Unknown scheme: {scheme}")
    return kq, vq


# Bytes per token per layer (including all metadata, 64B-burst-packable)
SCHEME_META = {
    "fp16":                   {"data_bytes": 768, "meta_bytes": 0,    "bytes_per_token": 768, "bursts_per_tok": 12.0,   "desc": "FP16 baseline"},
    "int8_sym_tok":           {"data_bytes": 384, "meta_bytes": 12,   "bytes_per_token": 396, "bursts_per_tok": 6.1875, "desc": "Sym INT8 K/V, per-head FP16 scale (99 bursts / 16 tok)"},
    "int8_po2_tok":           {"data_bytes": 384, "meta_bytes": 6,    "bytes_per_token": 390, "bursts_per_tok": 6.09375,"desc": "Sym INT8 K/V, per-head E8M0 shift scale (195 bursts / 32 tok)"},
    "int8_asym_tok":          {"data_bytes": 384, "meta_bytes": 24,   "bytes_per_token": 408, "bursts_per_tok": 6.375,  "desc": "Asym INT8 K/V, per-head FP16 scale+zp (102 bursts / 16 tok)"},
    "fp8_e4m3_tok":           {"data_bytes": 384, "meta_bytes": 12,   "bytes_per_token": 396, "bursts_per_tok": 6.1875, "desc": "FP8 E4M3 K/V, per-head FP16 scale (99 bursts / 16 tok)"},
    "k8sym_v4asym_tok":       {"data_bytes": 288, "meta_bytes": 18,   "bytes_per_token": 306, "bursts_per_tok": 4.78125,"desc": "Sym INT8 K + Asym INT4 V, per-head meta (153 bursts / 32 tok)"},
    "k8sym_v4asym_g32":       {"data_bytes": 288, "meta_bytes": 32,   "bytes_per_token": 320, "bursts_per_tok": 5.0,    "desc": "Sym INT8 K + Asym INT4 V (g32), 5 exact 64B bursts/tok"},
    "k4asym_tok_v4asym_tok":  {"data_bytes": 192, "meta_bytes": 24,   "bytes_per_token": 216, "bursts_per_tok": 3.375,  "desc": "Asym INT4 K/V per-head (27 bursts / 8 tok)"},
    "k4asym_g32_v4asym_g32":  {"data_bytes": 192, "meta_bytes": 48,   "bytes_per_token": 240, "bursts_per_tok": 3.75,   "desc": "Asym INT4 K/V group-32 (15 bursts / 4 tok)"},
    "k4sym_ch64_v4asym_tok":  {"data_bytes": 192, "meta_bytes": 18,   "bytes_per_token": 210, "bursts_per_tok": 3.28125,"desc": "KIVI Sym INT4 per-ch K (t64) + Asym INT4 V (210 bursts / 64 tok)"},
    "k4asym_ch64_v4asym_tok": {"data_bytes": 192, "meta_bytes": 24,   "bytes_per_token": 216, "bursts_per_tok": 3.375,  "desc": "KIVI Asym INT4 per-ch K (t64) + Asym INT4 V (27 bursts / 8 tok)"},
    "k4asym_ch64_v4asym_g32": {"data_bytes": 192, "meta_bytes": 36,   "bytes_per_token": 228, "bursts_per_tok": 3.5625, "desc": "KIVI Asym INT4 per-ch K (t64) + Asym INT4 V g32 (57 bursts / 16 tok)"},
}


def compute_attention_fp32(q, k, v, scale):
    scores = (q @ k.swapaxes(1, 2)) * scale
    peak = np.max(scores, axis=-1, keepdims=True)
    shifted = np.exp(scores - peak)
    out = (shifted @ v) / shifted.sum(axis=-1, keepdims=True)
    return out.reshape(-1, out.shape[-1])


def kl_divergence(logits_ref, logits_test):
    """KL(P_ref || P_test) in nats."""
    def log_softmax(x):
        x = x.astype(np.float64)
        m = np.max(x)
        return (x - m) - np.log(np.sum(np.exp(x - m)))
    lp_ref = log_softmax(logits_ref)
    lp_test = log_softmax(logits_test)
    p_ref = np.exp(lp_ref)
    return float(np.sum(p_ref * (lp_ref - lp_test)))


def capacity_stats(bytes_per_token, sink_fp16=0):
    sink_bytes = sink_fp16 * 768 * LAYERS
    rem_sram = CACHE_BYTES - sink_bytes
    warm_quant = min(PAST - sink_fp16, rem_sram // (LAYERS * bytes_per_token))
    warm_total = sink_fp16 + warm_quant
    cold_tokens = max(0, PAST - warm_total)
    cold_bytes = cold_tokens * bytes_per_token
    cold_bursts = math.ceil(cold_bytes / 64)
    return dict(
        warm_tokens_per_layer=int(warm_total),
        cold_tokens_per_layer=int(cold_tokens),
        cold_bytes_per_layer=int(cold_bytes),
        cold_bursts_per_layer=int(cold_bursts),
        dram_reduction_vs_fp16=round(2883840 / cold_bytes, 4) if cold_bytes > 0 else float("inf"),
    )


@torch.inference_mode()
def evaluate_family(model, tokenizer, family, schemes, sink_options=(0, 4)):
    ids = context_ids(tokenizer, PAST, family)
    prompt_sha256 = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    t0 = time.time()
    prefill = model.model(ids, use_cache=True)
    first_token = model.lm_head(prefill.last_hidden_state[:, -1:]).argmax(dim=-1)
    cached = prefill.past_key_values.to_legacy_cache()
    del prefill
    print(f"[{family}] prefill 4096 done in {time.time()-t0:.1f}s, first_token={int(first_token.item())}", flush=True)

    # First run FP16 baseline to get reference logits and layer-0 FP64 oracle
    l0_oracle = {}
    fp16_logits = None

    def run_scheme(scheme, sink_fp16):
        l0_metrics = {}
        layer_rel_l2 = []

        def hook(module, q, k, v, mask, scaling, dropout=0, **_):
            q_np, k_np, v_np = operands(q, k, v)
            if module.layer_idx == 0 and "ref" not in l0_oracle:
                l0_oracle["ref"] = dense_reference(q_np, k_np, v_np, scaling)
            kq, vq = apply_scheme(k_np, v_np, scheme, sink_fp16=sink_fp16)
            out = compute_attention_fp32(q_np, kq, vq, scaling)
            if module.layer_idx == 0:
                ref = l0_oracle["ref"]
                diff = out.astype(np.float64) - ref
                l0_metrics["max_abs_err"] = float(np.max(np.abs(diff)))
                l0_metrics["rel_l2_err"] = float(np.linalg.norm(diff) / np.linalg.norm(ref))
            return torch.from_numpy(out).unsqueeze(0).unsqueeze(0), None

        cache = DynamicCache.from_legacy_cache(cached)
        with patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": hook}):
            step = model(first_token, use_cache=True, past_key_values=cache)
        logits = step.logits[0, -1].cpu().numpy()
        return logits, l0_metrics

    fp16_logits, fp16_l0 = run_scheme("fp16", 0)
    top5_ref = list(np.argsort(fp16_logits)[-5:][::-1])
    top1_ref = int(top5_ref[0])
    sorted_ref = np.sort(fp16_logits)
    ref_margin = float(sorted_ref[-1] - sorted_ref[-2])

    results = []
    for scheme in schemes:
        sinks = (0,) if scheme == "fp16" else sink_options
        for sink in sinks:
            logits, l0 = run_scheme(scheme, sink)
            top5 = list(np.argsort(logits)[-5:][::-1])
            top1 = int(top5[0])
            drift = logits - fp16_logits
            kl = kl_divergence(fp16_logits, logits)
            meta = SCHEME_META[scheme]
            cap = capacity_stats(meta["bytes_per_token"], sink_fp16=sink)
            rec = dict(
                family=family,
                scheme=scheme,
                sink_fp16=sink,
                bytes_per_token=meta["bytes_per_token"],
                desc=meta["desc"],
                **cap,
                layer0_max_abs_err=l0["max_abs_err"],
                layer0_rel_l2_err=l0["rel_l2_err"],
                logits_max_abs_err=float(np.max(np.abs(drift))),
                logits_rel_l2_err=float(np.linalg.norm(drift) / np.linalg.norm(fp16_logits)),
                kl_divergence=kl,
                top1_match=bool(top1 == top1_ref),
                top1_token=top1,
                top1_ref=top1_ref,
                top5_overlap=len(set(top5) & set(top5_ref)),
                ref_top1_margin=ref_margin,
            )
            results.append(rec)
            print(
                f"  {scheme:24s} sink={sink} | {meta['bytes_per_token']:3d}B/tok | "
                f"cold={cap['cold_bursts_per_layer']:5d} ({cap['dram_reduction_vs_fp16']:.2f}x) | "
                f"L0_max={l0['max_abs_err']:.2e} L0_l2={l0['rel_l2_err']:.2e} | "
                f"KL={kl:.2e} top1={'OK' if rec['top1_match'] else 'MISS'} top5={rec['top5_overlap']}/5",
                flush=True,
            )
    return dict(family=family, prompt_sha256=prompt_sha256, first_token=int(first_token.item()),
                ref_top1_token=top1_ref, ref_top1_str=tokenizer.decode([top1_ref]),
                ref_top1_margin=ref_margin, records=results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("/tmp/smollm2-multilayer.KfKnRG"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)

    schemes = list(SCHEME_META.keys())
    all_out = dict(
        model="HuggingFaceTB/SmolLM2-135M-Instruct",
        revision=REVISION,
        context_length=PAST,
        attention_tokens=PAST + 1,
        families={},
    )
    for family in ("operations", "inventory"):
        all_out["families"][family] = evaluate_family(model, tokenizer, family, schemes, sink_options=(0, 4))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_out, indent=2) + "\n")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
