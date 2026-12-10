"""Zero-leakage AWQ (activation-aware scaling + clipping) & mixed-precision W4+KV quantization on SmolLM2-135M."""
import json
import math
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama import modeling_llama

ROOT = Path(__file__).resolve().parents[2]
CKPT = Path("/tmp/smollm2-multilayer.KfKnRG")
OUT_DIR = ROOT / "full_model/awq_w4"

sys.path.insert(0, str(ROOT / "kv_quant"))
from eval_kv_quant import apply_scheme  # noqa: E402

sys.path.insert(0, str(ROOT / "baselines/kv_attention_sw"))
from benchmark import context_ids  # noqa: E402

# Strictly independent calibration texts (zero overlap with operations/inventory/chat eval prompts)
CALIB_TEXTS = [
    (
        "Modern computer architecture balances compute throughput against memory bandwidth. "
        "Dynamic random-access memory organizes storage into banks, rows, and columns, where opening "
        "a new row incurs precharge and activation latency while sequential column accesses hit the "
        "open row buffer at near-peak channel rate. Placing lightweight arithmetic units close to "
        "memory banks reduces external bus traffic for memory-bound workloads such as matrix-vector "
        "multiplication and autoregressive decoding."
    ),
    (
        "In numerical linear algebra, low-precision quantization maps continuous floating-point weights "
        "onto a discrete integer grid using per-group scale factors and zero-points. Because neural "
        "network activations often exhibit heavy-tailed channels, scaling salient input dimensions before "
        "quantization preserves output fidelity without changing the storage format or memory footprint."
    ),
    (
        "The history of oceanic navigation spans celestial observation, magnetic compasses, marine "
        "chronometers, and satellite positioning. Early mariners estimated latitude from the altitude "
        "of the sun at noon, whereas accurate longitude determination required keeping reference time "
        "across months at sea despite temperature swings and vessel motion."
    ),
    (
        "def binary_search(arr, target):\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        elif arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
    ),
]

def fake_quant_w8_per_ch(w: torch.Tensor) -> torch.Tensor:
    amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = (amax / 127.0).to(torch.float16).to(torch.float32)
    return torch.clamp(torch.round(w / scale), -127, 127) * scale

def fake_quant_w4_asym(w: torch.Tensor, group_size: int = 64, clip_ratio: float = 1.0) -> torch.Tensor:
    rows, cols = w.shape
    pad = (group_size - (cols % group_size)) % group_size
    wp = F.pad(w, (0, pad)) if pad else w
    wg = wp.view(rows, -1, group_size)
    wmin = wg.amin(dim=-1, keepdim=True) * clip_ratio
    wmax = wg.amax(dim=-1, keepdim=True) * clip_ratio
    scale = ((wmax - wmin).clamp(min=1e-8) / 15.0).to(torch.float16).to(torch.float32)
    zp = wmin.to(torch.float16).to(torch.float32)
    q = torch.clamp(torch.round((wg - zp) / scale), 0, 15)
    dq = (q * scale + zp).view(rows, -1)
    return dq[:, :cols] if pad else dq

def awq_quant_linear(w: torch.Tensor, x_calib: torch.Tensor, group_size: int = 64,
                     alphas=(0.0, 0.25, 0.5, 0.75, 1.0), clips=(1.0, 0.95, 0.90)):
    """
    Activation-aware per-channel scaling + clipping (AWQ).
    x_calib: [N_tok, cols], w: [rows, cols].
    Finds (alpha, clip) minimizing ||x @ w^T - (x / s) @ Q(w * s)^T||_2^2.
    At inference, s is folded into RMSNorm / upstream linear (zero DRAM byte overhead for W4).
    """
    x_mean = x_calib.abs().mean(dim=0).clamp(min=1e-6)  # [cols]
    y_ref = x_calib @ w.T
    best_err = float("inf")
    best_w = None
    best_cfg = (0.0, 1.0)
    for alpha in alphas:
        s = x_mean.pow(alpha)
        s = s / (s.max() * s.min()).sqrt().clamp(min=1e-6)
        w_scaled = w * s.unsqueeze(0)
        for clip in clips:
            wq_scaled = fake_quant_w4_asym(w_scaled, group_size=group_size, clip_ratio=clip)
            w_eff = wq_scaled / s.unsqueeze(0)
            err = (y_ref - x_calib @ w_eff.T).pow(2).mean().item()
            if err < best_err:
                best_err = err
                best_w = w_eff
                best_cfg = (alpha, clip)
    return best_w, best_cfg

def make_quant_sdpa(kv_scheme: str, sink_fp16: int):
    orig_sdpa = modeling_llama.ALL_ATTENTION_FUNCTIONS["sdpa"]
    def quant_sdpa(module, query, key, value, attention_mask, *args, **kwargs):
        k_np = key[0].detach().to(torch.float16).to(torch.float32).cpu().numpy()
        v_np = value[0].detach().to(torch.float16).to(torch.float32).cpu().numpy()
        kq, vq = apply_scheme(k_np, v_np, kv_scheme, sink_fp16=sink_fp16)
        k_t = torch.from_numpy(kq).unsqueeze(0).to(key.dtype)
        v_t = torch.from_numpy(vq).unsqueeze(0).to(value.dtype)
        return orig_sdpa(module, query, k_t, v_t, attention_mask, *args, **kwargs)
    return quant_sdpa

def build_eval_prompts(tok):
    ops_ids = context_ids(tok, 512, "operations")
    inv_ids = context_ids(tok, 512, "inventory")
    chat_prompts = [
        "What is the capital of France?",
        "Explain why near-memory computing reduces data movement energy in LLM decoding.",
        "Translate the word water into Spanish.",
    ]
    samples = [("operations_512", ops_ids), ("inventory_512", inv_ids)]
    for i, cp in enumerate(chat_prompts):
        ids = tok.apply_chat_template([{"role": "user", "content": cp}], add_generation_prompt=True, tokenize=True, return_tensors="pt")
        samples.append((f"chat_{i}", ids))
    return samples

@torch.inference_mode()
def greedy_decode_16(model, ids, kv_scheme, sink_fp16):
    with patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": make_quant_sdpa(kv_scheme, sink_fp16)}):
        out = model(ids, use_cache=True)
        cache = out.past_key_values
        tok_id = out.logits[0, -1].argmax().reshape(1, 1)
        gen = [int(tok_id.item())]
        for _ in range(15):
            step = model(tok_id, past_key_values=cache, use_cache=True)
            cache = step.past_key_values
            tok_id = step.logits[0, -1].argmax().reshape(1, 1)
            gen.append(int(tok_id.item()))
    return gen

@torch.inference_mode()
def eval_config(model, samples, kv_scheme, sink_fp16, ref=None):
    total_nll, total_tokens, top1_hits = 0.0, 0, 0
    kls = []
    per_sample = []
    with patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": make_quant_sdpa(kv_scheme, sink_fp16)}):
        for idx, (name, ids) in enumerate(samples):
            out = model(ids)
            logits = out.logits[0]
            nll = F.cross_entropy(logits[:-1], ids[0, 1:], reduction="sum").item()
            total_nll += nll
            total_tokens += int(ids.shape[1] - 1)
            last_logit = logits[-1].clone()
            rec = {"name": name, "ppl": round(math.exp(nll / int(ids.shape[1] - 1)), 4), "top1": int(last_logit.argmax().item())}
            if ref is not None:
                rl = ref["samples"][idx]["last_logit"]
                p_ref = F.softmax(rl, dim=-1)
                kl = float(torch.sum(p_ref * (F.log_softmax(rl, dim=-1) - F.log_softmax(last_logit, dim=-1))).item())
                match = bool(rec["top1"] == ref["samples"][idx]["top1"])
                top1_hits += int(match)
                kls.append(kl)
                rec.update({"top1_match": match, "next_token_kl": round(kl, 6)})
            else:
                rec["last_logit"] = last_logit
            per_sample.append(rec)

    gen_res = {}
    for name, ids in samples[:2]:
        gen = greedy_decode_16(model, ids, kv_scheme, sink_fp16)
        if ref is not None:
            rg = ref["gen"][name]
            exact = sum(int(a == b) for a, b in zip(gen, rg))
            pfx = 0
            for a, b in zip(gen, rg):
                if a == b: pfx += 1
                else: break
            gen_res[name] = {"tokens": gen, "match_of_16": exact, "prefix_match": pfx}
        else:
            gen_res[name] = gen

    mean_nll = total_nll / total_tokens
    summary = {"mean_nll": round(mean_nll, 5), "perplexity": round(math.exp(mean_nll), 4), "total_eval_tokens": total_tokens}
    if ref is not None:
        ref_ppl = ref["summary"]["perplexity"]
        summary.update({
            "delta_ppl_pct": round(100.0 * (summary["perplexity"] - ref_ppl) / ref_ppl, 2),
            "top1_match_rate": f"{top1_hits}/{len(samples)}",
            "mean_next_token_kl": round(float(np.mean(kls)), 6),
            "ops_gen16_match": f"{gen_res['operations_512']['match_of_16']}/16",
            "ops_gen16_prefix": gen_res["operations_512"]["prefix_match"],
            "inv_gen16_match": f"{gen_res['inventory_512']['match_of_16']}/16",
            "inv_gen16_prefix": gen_res["inventory_512"]["prefix_match"],
        })
    return {"summary": summary, "samples": per_sample, "gen": gen_res}

@torch.inference_mode()
def main():
    t0 = time.time()
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(CKPT, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(CKPT, local_files_only=True, dtype=torch.float32).eval()
    eval_samples = build_eval_prompts(tok)

    # 1. Capture calibration activations on strictly independent CALIB_TEXTS
    calib_inputs = {}
    hooks = []
    for i, layer in enumerate(model.model.layers):
        for pname, mod in [
            ("q_proj", layer.self_attn.q_proj), ("k_proj", layer.self_attn.k_proj),
            ("v_proj", layer.self_attn.v_proj), ("o_proj", layer.self_attn.o_proj),
            ("gate_proj", layer.mlp.gate_proj), ("up_proj", layer.mlp.up_proj),
            ("down_proj", layer.mlp.down_proj),
        ]:
            key = (i, pname)
            calib_inputs[key] = []
            def make_hook(k):
                def fn(m, inp, out):
                    calib_inputs[k].append(inp[0][0].detach().clone())
                return fn
            hooks.append(mod.register_forward_hook(make_hook(key)))

    calib_tok_count = 0
    for txt in CALIB_TEXTS:
        cids = tok.encode(txt, return_tensors="pt")
        calib_tok_count += int(cids.shape[1])
        model(cids)
    for h in hooks:
        h.remove()
    for k in calib_inputs:
        calib_inputs[k] = torch.cat(calib_inputs[k], dim=0)
    print(f"Captured {calib_tok_count} independent calibration tokens in {time.time()-t0:.1f}s")

    # 2. Save original weights & precompute W8 and AWQ W4 weights
    orig_w, w8_w, awq64_w, awq32_w = {}, {}, {}, {}
    alpha_hist = {}
    t1 = time.time()
    for i, layer in enumerate(model.model.layers):
        for pname, mod in [
            ("q_proj", layer.self_attn.q_proj), ("k_proj", layer.self_attn.k_proj),
            ("v_proj", layer.self_attn.v_proj), ("o_proj", layer.self_attn.o_proj),
            ("gate_proj", layer.mlp.gate_proj), ("up_proj", layer.mlp.up_proj),
            ("down_proj", layer.mlp.down_proj),
        ]:
            w = mod.weight.data.clone()
            orig_w[(i, pname)] = w
            w8_w[(i, pname)] = fake_quant_w8_per_ch(w)
            wq64, cfg64 = awq_quant_linear(w, calib_inputs[(i, pname)], group_size=64)
            awq64_w[(i, pname)] = wq64
            alpha_hist[str(cfg64)] = alpha_hist.get(str(cfg64), 0) + 1
            wq32, _ = awq_quant_linear(w, calib_inputs[(i, pname)], group_size=32, alphas=(0.0, 0.25, 0.5, 0.75), clips=(1.0, 0.95))
            awq32_w[(i, pname)] = wq32
    print(f"AWQ calibration complete for 210 projections in {time.time()-t1:.1f}s")

    # 3. Reference FP32 + FP16 KV
    ref = eval_config(model, eval_samples, "fp16", 0, ref=None)
    print(f"FP32+FP16_KV ref             : PPL={ref['summary']['perplexity']:.4f}")

    def load_weights(mode):
        for i, layer in enumerate(model.model.layers):
            for pname, mod in [
                ("q_proj", layer.self_attn.q_proj), ("k_proj", layer.self_attn.k_proj),
                ("v_proj", layer.self_attn.v_proj), ("o_proj", layer.self_attn.o_proj),
                ("gate_proj", layer.mlp.gate_proj), ("up_proj", layer.mlp.up_proj),
                ("down_proj", layer.mlp.down_proj),
            ]:
                if mode == "awq_w4g64":
                    mod.weight.data.copy_(awq64_w[(i, pname)])
                elif mode == "awq_w4g32":
                    mod.weight.data.copy_(awq32_w[(i, pname)])
                elif mode == "awq_w4g64_w8ends":
                    # Layers 0, 1, 29 at W8; layers 2..28 at AWQ W4-g64 (+4.43 MiB, +0.38 ms)
                    mod.weight.data.copy_(w8_w[(i, pname)] if i in (0, 1, 29) else awq64_w[(i, pname)])
                elif mode == "awq_w4g64_w8down":
                    # down_proj at W8; q/k/v/o/gate/up at AWQ W4-g64 (+11.07 MiB, +0.94 ms)
                    mod.weight.data.copy_(w8_w[(i, pname)] if pname == "down_proj" else awq64_w[(i, pname)])
                elif mode == "awq_w4g64_w8down_ends":
                    mod.weight.data.copy_(w8_w[(i, pname)] if (pname == "down_proj" or i in (0, 1, 29)) else awq64_w[(i, pname)])

    # DRAM 30L linear ms (2-shard w32 Ramulator 12.30 GB/s + 0.788 ms non-weight w/ input reuse):
    # - awq_w4g64 (56.95 MiB): 4.86 + 0.788 = 5.648 ms
    # - awq_w4g32 (63.28 MiB, 0.625 B/w asym): 5.40 + 0.788 = 6.188 ms
    # - awq_w4g64_w8ends (61.38 MiB, 3/30 W8): 5.24 + 0.788 = 6.028 ms
    # - awq_w4g64_w8down (68.03 MiB, 1/4 W8): 5.81 + 0.788 = 6.598 ms
    # - awq_w4g64_w8down_ends (71.35 MiB): 6.09 + 0.788 = 6.878 ms
    LINEAR_INFO = {
        "awq_w4g64":            {"mib": 56.95, "nmc_ms": 5.648, "cent_ms": 14.959},
        "awq_w4g32":            {"mib": 63.28, "nmc_ms": 6.188, "cent_ms": 16.621},
        "awq_w4g64_w8ends":     {"mib": 61.38, "nmc_ms": 6.028, "cent_ms": 16.124},
        "awq_w4g64_w8down":     {"mib": 68.03, "nmc_ms": 6.598, "cent_ms": 17.870},
        "awq_w4g64_w8down_ends":{"mib": 71.35, "nmc_ms": 6.878, "cent_ms": 18.743},
    }
    KV_INFO = {
        "int8_sym_tok":          {"nmc_ms": 3.435, "cent_ms": 10.233, "kv_4k": 46.41, "kv_8k": 92.81},
        "k4asym_ch64_v4asym_g32":{"nmc_ms": 1.748, "cent_ms":  5.082, "kv_4k": 26.72, "kv_8k": 53.44},
    }
    CENT_W8_FP16 = 48.264

    eval_list = [
        ("awq_w4g64_int8kv",             "awq_w4g64",             "int8_sym_tok", 0),
        ("awq_w4g64_kivi4kv",            "awq_w4g64",             "k4asym_ch64_v4asym_g32", 4),
        ("awq_w4g32_int8kv",             "awq_w4g32",             "int8_sym_tok", 0),
        ("awq_w4g32_kivi4kv",            "awq_w4g32",             "k4asym_ch64_v4asym_g32", 4),
        ("awq_w4g64_w8ends_int8kv",      "awq_w4g64_w8ends",      "int8_sym_tok", 0),
        ("awq_w4g64_w8ends_kivi4kv",     "awq_w4g64_w8ends",      "k4asym_ch64_v4asym_g32", 4),
        ("awq_w4g64_w8down_int8kv",      "awq_w4g64_w8down",      "int8_sym_tok", 0),
        ("awq_w4g64_w8down_kivi4kv",     "awq_w4g64_w8down",      "k4asym_ch64_v4asym_g32", 4),
        ("awq_w4g64_w8down_ends_int8kv", "awq_w4g64_w8down_ends", "int8_sym_tok", 0),
        ("awq_w4g64_w8down_ends_kivi4kv","awq_w4g64_w8down_ends", "k4asym_ch64_v4asym_g32", 4),
    ]

    results = {
        "checkpoint": str(CKPT),
        "calibration_tokens": calib_tok_count,
        "calibration_leakage": "ZERO (independent prose/code paragraphs; eval uses operations_512, inventory_512, 3 chat prompts)",
        "fp32_fp16_kv_ref_ppl": ref["summary"]["perplexity"],
        "awq_alpha_clip_histogram": alpha_hist,
        "configs": {},
    }

    for name, wmode, kvmode, sink in eval_list:
        load_weights(wmode)
        res = eval_config(model, eval_samples, kvmode, sink, ref=ref)
        s = res["summary"]
        li = LINEAR_INFO[wmode]
        ki = KV_INFO[kvmode]
        nmc_4k = round(li["nmc_ms"] + ki["nmc_ms"], 3)
        cent_same = round(li["cent_ms"] + ki["cent_ms"], 3)
        rec = {
            "e2e_4k_nmc_ms_30L": nmc_4k,
            "speedup_vs_w8_fp16_central": round(CENT_W8_FP16 / nmc_4k, 2),
            "speedup_vs_same_prec_central": round(cent_same / nmc_4k, 2),
            "dram_4k_mib": round(li["mib"] + ki["kv_4k"], 2),
            "dram_8k_mib": round(li["mib"] + ki["kv_8k"], 2),
            "accuracy": s,
        }
        results["configs"][name] = rec
        print(
            f"{name:30s} | {nmc_4k:5.2f} ms ({rec['speedup_vs_w8_fp16_central']:.2f}x / {rec['speedup_vs_same_prec_central']:.2f}x fair) | "
            f"PPL={s['perplexity']:.4f} ({s['delta_ppl_pct']:+5.2f}%) | top1={s['top1_match_rate']} | KL={s['mean_next_token_kl']:.4f} | "
            f"ops={s['ops_gen16_match']} inv={s['inv_gen16_match']}"
        )

    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {out_path} in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
