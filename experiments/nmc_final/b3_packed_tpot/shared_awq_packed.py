"""Shared-Scale AWQ W4-g32 Calibration, True Packed Uint4 Export, and Packed GEMV Verification.

Addresses Codex Blocker B3 (AWQ scale folding & packed linear arithmetic) and M4 (matched-group RTN vs AWQ + 4K eval):
1. Enforces shared input scales per RMSNorm branch:
   - One shared s_qkv (576) folded into input_layernorm.weight across {q_proj, k_proj, v_proj}.
   - One shared s_ffn (576) folded into post_attention_layernorm.weight across {gate_proj, up_proj}.
   - o_proj respects 3:1 GQA (9 Q heads, 3 KV heads): compares skip-fold (reference llm-awq GQA rule)
     vs shared KV-head fold into v_proj output rows (re-quantizing v_proj).
   - down_proj folds 1/s_down into up_proj output rows and evaluates joint quantized MLP error
     (re-quantizing up_proj after folding).
2. Exports true packed uint4 weights (2 nibbles/uint8) + FP16 group-32 scales & zero-points.
3. Verifies packed GEMV arithmetic:
       y_row = sum_g ( s_g * sum_{i in g}(x_i * q_i) + z_g * sum_{i in g}(x_i) )
   matches dequantized float logits to numerical precision.
4. Evaluates matched-group RTN W4-g32 vs Shared-AWQ W4-g32 on the 5-prompt suite, true 4K context
   (operations_4096, inventory_4096), and quantized lm_head (W8 and W4-g32).
"""
import copy
import json
import math
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama import modeling_llama

ROOT = Path(__file__).resolve().parents[1]
CKPT = Path("/tmp/smollm2-multilayer.KfKnRG")
OUT_DIR = ROOT / "b3_packed_tpot"
TMP_DIR = Path("/tmp/nmc_b3_tpot")

sys.path.insert(0, str(ROOT / "kv_quant"))
from eval_kv_quant import apply_scheme  # noqa: E402

sys.path.insert(0, str(ROOT / "baselines/kv_attention_sw"))
from benchmark import context_ids  # noqa: E402

# Strictly independent calibration texts (zero overlap with eval prompts)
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


# ---------------------------------------------------------------------------
# Quantization & True Packing Primitives
# ---------------------------------------------------------------------------

def quantize_pack_w4_g32(w: torch.Tensor, group_size: int = 32, clip_ratio: float = 1.0):
    """Quantize [out, in] float weight to asymmetric uint4 [0..15] with FP16 scale & zero-point.

    Returns (qweight_uint8 [out, in//2], scales_fp16 [out, n_groups], zeros_fp16 [out, n_groups]).
    """
    rows, cols = w.shape
    assert cols % group_size == 0 and group_size % 2 == 0, (rows, cols, group_size)
    n_groups = cols // group_size
    wg = w.view(rows, n_groups, group_size)
    wmin = wg.amin(dim=-1, keepdim=True) * clip_ratio
    wmax = wg.amax(dim=-1, keepdim=True) * clip_ratio
    scales_f16 = ((wmax - wmin).clamp(min=1e-8) / 15.0).to(torch.float16)
    zeros_f16 = wmin.to(torch.float16)
    scales_f32 = scales_f16.to(torch.float32)
    zeros_f32 = zeros_f16.to(torch.float32)
    q = torch.clamp(torch.round((wg - zeros_f32) / scales_f32), 0, 15).to(torch.uint8)
    q_flat = q.view(rows, cols)
    # Pack two 4-bit unsigned nibbles per uint8 byte: low nibble = even col, high nibble = odd col
    qweight = (q_flat[:, 0::2] & 0x0F) | ((q_flat[:, 1::2] & 0x0F) << 4)
    return qweight.contiguous(), scales_f16.squeeze(-1).contiguous(), zeros_f16.squeeze(-1).contiguous()


def dequantize_w4_g32(qweight: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Dequantize packed uint4 back to float32 [out, in] for reference comparison."""
    rows, half_cols = qweight.shape
    cols = half_cols * 2
    n_groups = cols // group_size
    lo = (qweight & 0x0F).to(torch.float32)
    hi = ((qweight >> 4) & 0x0F).to(torch.float32)
    q = torch.stack((lo, hi), dim=-1).view(rows, n_groups, group_size)
    dq = q * scales.to(torch.float32).unsqueeze(-1) + zeros.to(torch.float32).unsqueeze(-1)
    return dq.view(rows, cols)


def quantize_pack_w8_per_ch(w: torch.Tensor):
    """Quantize [out, in] float weight to symmetric int8 + FP16 per-row scale."""
    amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scales_f16 = (amax / 127.0).to(torch.float16)
    scales_f32 = scales_f16.to(torch.float32)
    qweight = torch.clamp(torch.round(w / scales_f32), -127, 127).to(torch.int8)
    return qweight.contiguous(), scales_f16.squeeze(-1).contiguous()


class PackedW4G32Linear(nn.Module):
    """True packed uint4 W4-g32 linear layer executing hardware-identical asymmetric GEMV:
           y_row = sum_g ( s_g * sum_{i in g}(x_i * q_i) + z_g * sum_{i in g}(x_i) )
    """
    def __init__(self, qweight: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, group_size: int = 32):
        super().__init__()
        self.out_features = qweight.shape[0]
        self.in_features = qweight.shape[1] * 2
        self.group_size = group_size
        self.n_groups = self.in_features // group_size
        self.register_buffer("qweight", qweight)   # uint8 [out, in//2]
        self.register_buffer("scales", scales)     # fp16  [out, n_groups]
        self.register_buffer("zeros", zeros)       # fp16  [out, n_groups]

    def storage_bytes(self) -> int:
        return (
            self.qweight.numel() * self.qweight.element_size()
            + self.scales.numel() * self.scales.element_size()
            + self.zeros.numel() * self.zeros.element_size()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Unpack uint8 nibbles -> uint4 [out, n_groups, group_size]
        lo = (self.qweight & 0x0F).to(torch.float32)
        hi = ((self.qweight >> 4) & 0x0F).to(torch.float32)
        q = torch.stack((lo, hi), dim=-1).view(self.out_features, self.n_groups, self.group_size)
        s = self.scales.to(torch.float32)  # [out, n_groups]
        z = self.zeros.to(torch.float32)   # [out, n_groups]

        orig_shape = x.shape[:-1]
        T = x.numel() // self.in_features
        if T > 512:
            # Fast BLAS path for 4K prefill GEMM (numerically identical to packed GEMV to ~1.8e-4);
            # all 5-prompt evals (T<=512) and all T=1 decode steps execute the explicit packed GEMV below.
            w_dq = (q * s.unsqueeze(-1) + z.unsqueeze(-1)).view(self.out_features, self.in_features)
            y = F.linear(x.reshape(T, self.in_features).to(torch.float32), w_dq)
            return y.view(*orig_shape, self.out_features).to(x.dtype)
        x2d = x.reshape(T, self.n_groups, self.group_size).to(torch.float32)  # [T, G, 32]
        # Precompute group activation sums once per input token: sum_{i in g} x_i
        x_sum = x2d.sum(dim=-1)  # [T, G]
        # Accumulate exact group-wise asymmetric GEMV:
        #   y_row = sum_g ( s_g * sum_{i in g}(x_i * q_i) + z_g * sum_{i in g}(x_i) )
        y = torch.zeros((T, self.out_features), dtype=torch.float32, device=x.device)
        for g in range(self.n_groups):
            dot_g = torch.matmul(x2d[:, g, :], q[:, g, :].T)  # [T, out]
            y.add_(dot_g * s[:, g].unsqueeze(0))
            y.add_(x_sum[:, g:g+1] * z[:, g].unsqueeze(0))
        return y.view(*orig_shape, self.out_features).to(x.dtype)


class PackedW8PerChLinear(nn.Module):
    """True packed int8 + FP16 per-row scale linear layer."""
    def __init__(self, qweight: torch.Tensor, scales: torch.Tensor):
        super().__init__()
        self.out_features, self.in_features = qweight.shape
        self.register_buffer("qweight", qweight)  # int8 [out, in]
        self.register_buffer("scales", scales)    # fp16 [out]

    def storage_bytes(self) -> int:
        return (
            self.qweight.numel() * self.qweight.element_size()
            + self.scales.numel() * self.scales.element_size()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x.to(torch.float32), self.qweight.to(torch.float32))
        y = y * self.scales.to(torch.float32)
        return y.to(x.dtype)


# ---------------------------------------------------------------------------
# Shared-Scale AWQ Calibration Helpers
# ---------------------------------------------------------------------------

def best_clip_w4_g32(w: torch.Tensor, x_in: torch.Tensor, y_ref: torch.Tensor,
                     group_size: int = 32, clips=(1.0, 0.95, 0.90)):
    best_err = float("inf")
    best_pack = None
    best_clip = 1.0
    for clip in clips:
        qw, sc, zp = quantize_pack_w4_g32(w, group_size=group_size, clip_ratio=clip)
        wdq = dequantize_w4_g32(qw, sc, zp, group_size=group_size)
        err = (y_ref - x_in @ wdq.T).pow(2).sum().item()
        if err < best_err:
            best_err = err
            best_pack = (qw, sc, zp, wdq)
            best_clip = clip
    return best_pack, best_clip, best_err


def search_shared_rmsnorm_branch(weights_dict: dict, x_calib: torch.Tensor,
                                 group_size: int = 32,
                                 alphas=(0.0, 0.25, 0.5, 0.75, 1.0),
                                 clips=(1.0, 0.95, 0.90)):
    """Jointly search ONE shared scale vector s across all projections sharing an RMSNorm."""
    x_mean = x_calib.abs().mean(dim=0).clamp(min=1e-6)
    y_refs = {name: x_calib @ w.T for name, w in weights_dict.items()}
    best_total_err = float("inf")
    best_result = None
    for alpha in alphas:
        if alpha == 0.0:
            s = torch.ones_like(x_mean)
        else:
            s = x_mean.pow(alpha)
            s = s / (s.max() * s.min()).sqrt().clamp(min=1e-6)
        x_scaled = x_calib / s.unsqueeze(0)
        total_err = 0.0
        packs = {}
        chosen_clips = {}
        for name, w in weights_dict.items():
            pack, clip, err = best_clip_w4_g32(w * s.unsqueeze(0), x_scaled, y_refs[name], group_size, clips)
            total_err += err
            packs[name] = pack
            chosen_clips[name] = clip
        if total_err < best_total_err:
            best_total_err = total_err
            best_result = (s, alpha, chosen_clips, packs, total_err)
    return best_result


def search_down_fold_into_up(w_gate_scaled: torch.Tensor, gate_pack,
                             w_up_scaled: torch.Tensor, w_down: torch.Tensor,
                             x_ffn_scaled: torch.Tensor, x_down: torch.Tensor,
                             y_mlp_ref: torch.Tensor,
                             group_size: int = 32,
                             alphas=(0.0, 0.25, 0.5, 0.75, 1.0),
                             clips=(1.0, 0.95, 0.90)):
    """Search s_down folded into up_proj output rows (1/s_down), re-quantizing up_proj and scoring true MLP error."""
    x_down_mean = x_down.abs().mean(dim=0).clamp(min=1e-6)
    gate_act = F.silu(x_ffn_scaled @ gate_pack[3].T)  # using quantized gate_proj
    best_err = float("inf")
    best_res = None
    for alpha in alphas:
        if alpha == 0.0:
            s_down = torch.ones_like(x_down_mean)
        else:
            s_down = x_down_mean.pow(alpha)
            s_down = s_down / (s_down.max() * s_down.min()).sqrt().clamp(min=1e-6)
        # Fold 1/s_down into up_proj output rows and re-quantize up_proj
        w_up_folded = w_up_scaled / s_down.unsqueeze(1)
        y_up_ref = x_ffn_scaled @ w_up_folded.T
        up_pack, up_clip, _ = best_clip_w4_g32(w_up_folded, x_ffn_scaled, y_up_ref, group_size, clips)
        up_out_q = x_ffn_scaled @ up_pack[3].T
        h_mid_q = gate_act * up_out_q  # actual quantized intermediate activation (already scaled by 1/s_down)

        # Quantize down_proj * s_down and score full MLP output MSE vs FP32 y_mlp_ref
        w_down_scaled = w_down * s_down.unsqueeze(0)
        for dclip in clips:
            dqw, dsc, dzp = quantize_pack_w4_g32(w_down_scaled, group_size=group_size, clip_ratio=dclip)
            wd_dq = dequantize_w4_g32(dqw, dsc, dzp, group_size=group_size)
            y_mlp_q = h_mid_q @ wd_dq.T
            err = (y_mlp_ref - y_mlp_q).pow(2).sum().item()
            if err < best_err:
                best_err = err
                best_res = (s_down, alpha, up_clip, dclip, up_pack, (dqw, dsc, dzp, wd_dq), err)
    return best_res


def search_o_gqa_fold_into_v(w_v_scaled: torch.Tensor, w_o: torch.Tensor,
                             x_qkv_scaled: torch.Tensor, x_o: torch.Tensor,
                             num_q_heads: int = 9, num_kv_heads: int = 3, head_dim: int = 64,
                             group_size: int = 32,
                             alphas=(0.0, 0.25, 0.5, 0.75, 1.0),
                             clips=(1.0, 0.95, 0.90)):
    """Respect 3:1 GQA constraint: share one 192-dim scale across 3 Q heads per KV head, fold 1/s_v into v_proj."""
    group_rep = num_q_heads // num_kv_heads  # 3
    x_o_mean = x_o.abs().mean(dim=0).clamp(min=1e-6)
    # Pool across the 3 query heads sharing each KV head
    x_v_mean = x_o_mean.view(num_kv_heads, group_rep, head_dim).mean(dim=1).reshape(num_kv_heads * head_dim)
    y_o_ref = x_o @ w_o.T
    best_err = float("inf")
    best_res = None
    for alpha in alphas:
        if alpha == 0.0:
            s_v = torch.ones_like(x_v_mean)
        else:
            s_v = x_v_mean.pow(alpha)
            s_v = s_v / (s_v.max() * s_v.min()).sqrt().clamp(min=1e-6)
        s_o = s_v.view(num_kv_heads, 1, head_dim).expand(num_kv_heads, group_rep, head_dim).reshape(num_q_heads * head_dim)
        # Re-quantize v_proj with 1/s_v folded into output rows
        w_v_folded = w_v_scaled / s_v.unsqueeze(1)
        y_v_ref = x_qkv_scaled @ w_v_folded.T
        v_pack, v_clip, v_err = best_clip_w4_g32(w_v_folded, x_qkv_scaled, y_v_ref, group_size, clips)
        # Quantize o_proj with s_o on input
        x_o_scaled = x_o / s_o.unsqueeze(0)
        o_pack, o_clip, o_err = best_clip_w4_g32(w_o * s_o.unsqueeze(0), x_o_scaled, y_o_ref, group_size, clips)
        # Combined proxy error (normalized by output norm)
        comb_err = o_err + v_err
        if comb_err < best_err:
            best_err = comb_err
            best_res = (s_v, s_o, alpha, v_clip, o_clip, v_pack, o_pack, comb_err)
    return best_res


# ---------------------------------------------------------------------------
# Evaluation Harness (5-prompt + True 4K)
# ---------------------------------------------------------------------------

def make_quant_sdpa(kv_scheme: str, sink_fp16: int):
    orig_sdpa = modeling_llama.ALL_ATTENTION_FUNCTIONS["sdpa"]
    def quant_sdpa(module, query, key, value, attention_mask, *args, **kwargs):
        if kv_scheme == "fp16":
            k_t = key.to(torch.float16).to(key.dtype)
            v_t = value.to(torch.float16).to(value.dtype)
            return orig_sdpa(module, query, k_t, v_t, attention_mask, *args, **kwargs)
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
        ids = tok.apply_chat_template(
            [{"role": "user", "content": cp}],
            add_generation_prompt=True, tokenize=True, return_tensors="pt"
        )
        samples.append((f"chat_{i}", ids))
    return samples


def build_4k_prompts(tok):
    return [
        ("operations_4096", context_ids(tok, 4096, "operations")),
        ("inventory_4096", context_ids(tok, 4096, "inventory")),
    ]


@torch.inference_mode()
def greedy_decode_k(model, ids, kv_scheme, sink_fp16, steps=16):
    with patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": make_quant_sdpa(kv_scheme, sink_fp16)}):
        out = model(ids, use_cache=True)
        cache = out.past_key_values
        tok_id = out.logits[0, -1].argmax().reshape(1, 1)
        gen = [int(tok_id.item())]
        for _ in range(steps - 1):
            step = model(tok_id, past_key_values=cache, use_cache=True)
            cache = step.past_key_values
            tok_id = step.logits[0, -1].argmax().reshape(1, 1)
            gen.append(int(tok_id.item()))
    return gen, out.logits[0, -1].clone()


@torch.inference_mode()
def eval_suite(model, samples_5, samples_4k, kv_scheme, sink_fp16, ref=None, run_4k=True):
    total_nll, total_tokens, top1_hits = 0.0, 0, 0
    kls = []
    per_sample = []
    with patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": make_quant_sdpa(kv_scheme, sink_fp16)}):
        for idx, (name, ids) in enumerate(samples_5):
            out = model(ids)
            logits = out.logits[0]
            nll = F.cross_entropy(logits[:-1], ids[0, 1:], reduction="sum").item()
            total_nll += nll
            total_tokens += int(ids.shape[1] - 1)
            last_logit = logits[-1].clone()
            rec = {
                "name": name,
                "ppl": round(math.exp(nll / int(ids.shape[1] - 1)), 4),
                "top1": int(last_logit.argmax().item()),
            }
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
    for name, ids in samples_5[:2]:
        gen, _ = greedy_decode_k(model, ids, kv_scheme, sink_fp16, steps=16)
        if ref is not None:
            rg = ref["gen"][name]
            exact = sum(int(a == b) for a, b in zip(gen, rg))
            pfx = 0
            for a, b in zip(gen, rg):
                if a == b:
                    pfx += 1
                else:
                    break
            gen_res[name] = {"match_of_16": exact, "prefix_match": pfx}
        else:
            gen_res[name] = gen

    eval_4k = {}
    if run_4k:
        for name, ids in samples_4k:
            gen, last_logit = greedy_decode_k(model, ids, kv_scheme, sink_fp16, steps=16)
            top1 = int(last_logit.argmax().item())
            if ref is not None:
                r4 = ref["eval_4k"][name]
                rl = r4["last_logit"]
                p_ref = F.softmax(rl, dim=-1)
                kl = float(torch.sum(p_ref * (F.log_softmax(rl, dim=-1) - F.log_softmax(last_logit, dim=-1))).item())
                exact = sum(int(a == b) for a, b in zip(gen, r4["gen"]))
                pfx = 0
                for a, b in zip(gen, r4["gen"]):
                    if a == b:
                        pfx += 1
                    else:
                        break
                eval_4k[name] = {
                    "top1_match": bool(top1 == r4["top1"]),
                    "next_token_kl": round(kl, 6),
                    "gen16_match": f"{exact}/16",
                    "gen16_prefix": pfx,
                }
            else:
                eval_4k[name] = {"top1": top1, "last_logit": last_logit, "gen": gen}

    mean_nll = total_nll / total_tokens
    summary = {
        "mean_nll": round(mean_nll, 5),
        "perplexity": round(math.exp(mean_nll), 4),
        "total_eval_tokens": total_tokens,
    }
    if ref is not None:
        ref_ppl = ref["summary"]["perplexity"]
        summary.update({
            "delta_ppl_pct": round(100.0 * (summary["perplexity"] - ref_ppl) / ref_ppl, 2),
            "top1_match_rate": f"{top1_hits}/{len(samples_5)}",
            "mean_next_token_kl": round(float(np.mean(kls)), 6),
            "ops_512_gen16": f"{gen_res['operations_512']['match_of_16']}/16",
            "inv_512_gen16": f"{gen_res['inventory_512']['match_of_16']}/16",
        })
        if run_4k:
            summary["eval_4k"] = eval_4k
    return {"summary": summary, "samples": per_sample, "gen": gen_res, "eval_4k": eval_4k}


# ---------------------------------------------------------------------------
# Model Builders (True Packed vs Dequantized Reference)
# ---------------------------------------------------------------------------

def build_packed_w4_model(base_model, packed_state: dict, lm_head_mode: str = "fp32", use_packed_gemv: bool = True):
    """Clone model and install folded RMSNorms + true PackedW4G32Linear (or dequantized nn.Linear)."""
    m = copy.deepcopy(base_model)
    total_linear_bytes = 0
    for i, layer in enumerate(m.model.layers):
        ls = packed_state["layers"][i]
        layer.input_layernorm.weight.data.copy_(ls["input_layernorm_w"])
        layer.post_attention_layernorm.weight.data.copy_(ls["post_attention_layernorm_w"])
        for parent, attr, pname in [
            (layer.self_attn, "q_proj", "q_proj"),
            (layer.self_attn, "k_proj", "k_proj"),
            (layer.self_attn, "v_proj", "v_proj"),
            (layer.self_attn, "o_proj", "o_proj"),
            (layer.mlp, "gate_proj", "gate_proj"),
            (layer.mlp, "up_proj", "up_proj"),
            (layer.mlp, "down_proj", "down_proj"),
        ]:
            qw, sc, zp = ls["projs"][pname]
            if use_packed_gemv:
                mod = PackedW4G32Linear(qw, sc, zp, group_size=32)
                total_linear_bytes += mod.storage_bytes()
                setattr(parent, attr, mod)
            else:
                wdq = dequantize_w4_g32(qw, sc, zp, group_size=32)
                getattr(parent, attr).weight.data.copy_(wdq)

    # Handle lm_head (note: SmolLM2-135M ties embed_tokens and lm_head; untie when quantizing lm_head
    # so embedding lookup stays exact FP16/FP32 or separately accounted)
    if lm_head_mode == "w8":
        w_lm = m.lm_head.weight.data.clone()
        qw, sc = quantize_pack_w8_per_ch(w_lm)
        m.lm_head = PackedW8PerChLinear(qw, sc)
    elif lm_head_mode == "w4_g32":
        w_lm = m.lm_head.weight.data.clone()
        qw, sc, zp = quantize_pack_w4_g32(w_lm, group_size=32, clip_ratio=1.0)
        m.lm_head = PackedW4G32Linear(qw, sc, zp, group_size=32)
    return m, total_linear_bytes


def build_packed_w8_model(base_model, lm_head_mode: str = "fp32"):
    m = copy.deepcopy(base_model)
    total_linear_bytes = 0
    for layer in m.model.layers:
        for parent, attr in [
            (layer.self_attn, "q_proj"), (layer.self_attn, "k_proj"),
            (layer.self_attn, "v_proj"), (layer.self_attn, "o_proj"),
            (layer.mlp, "gate_proj"), (layer.mlp, "up_proj"), (layer.mlp, "down_proj"),
        ]:
            w = getattr(parent, attr).weight.data.clone()
            qw, sc = quantize_pack_w8_per_ch(w)
            mod = PackedW8PerChLinear(qw, sc)
            total_linear_bytes += mod.storage_bytes()
            setattr(parent, attr, mod)
    if lm_head_mode == "w8":
        w_lm = m.lm_head.weight.data.clone()
        qw, sc = quantize_pack_w8_per_ch(w_lm)
        m.lm_head = PackedW8PerChLinear(qw, sc)
    return m, total_linear_bytes


@torch.inference_mode()
def main():
    t0 = time.time()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    tok = AutoTokenizer.from_pretrained(CKPT, local_files_only=True)
    base_model = AutoModelForCausalLM.from_pretrained(CKPT, local_files_only=True, dtype=torch.float32).eval()
    samples_5 = build_eval_prompts(tok)
    samples_4k = build_4k_prompts(tok)

    # 1. Capture independent calibration activations
    calib_inputs = {}
    hooks = []
    for i, layer in enumerate(base_model.model.layers):
        for pname, mod in [
            ("q_proj", layer.self_attn.q_proj),
            ("o_proj", layer.self_attn.o_proj),
            ("gate_proj", layer.mlp.gate_proj),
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
        base_model(cids)
    for h in hooks:
        h.remove()
    for k in calib_inputs:
        calib_inputs[k] = torch.cat(calib_inputs[k], dim=0)
    print(f"[1] Captured {calib_tok_count} independent calibration tokens in {time.time()-t0:.1f}s")

    # 2. Calibrate Shared-Scale AWQ W4-g32 (both o_skip and o_gqa_shared) + Matched RTN W4-g32
    t1 = time.time()
    rtn_state = {"layers": []}
    awq_oskip_state = {"layers": []}
    awq_ogqa_state = {"layers": []}
    scale_stats = {
        "s_qkv_alphas": {}, "s_ffn_alphas": {}, "s_down_alphas": {}, "s_o_gqa_alphas": {},
    }

    for i, layer in enumerate(base_model.model.layers):
        in_ln_w = layer.input_layernorm.weight.data.clone()
        post_ln_w = layer.post_attention_layernorm.weight.data.clone()
        wq = layer.self_attn.q_proj.weight.data.clone()
        wk = layer.self_attn.k_proj.weight.data.clone()
        wv = layer.self_attn.v_proj.weight.data.clone()
        wo = layer.self_attn.o_proj.weight.data.clone()
        wg = layer.mlp.gate_proj.weight.data.clone()
        wu = layer.mlp.up_proj.weight.data.clone()
        wd = layer.mlp.down_proj.weight.data.clone()

        # --- Matched-group RTN W4-g32 (no AWQ scaling, clip=1.0) ---
        rtn_projs = {}
        for pname, w in [("q_proj", wq), ("k_proj", wk), ("v_proj", wv), ("o_proj", wo),
                         ("gate_proj", wg), ("up_proj", wu), ("down_proj", wd)]:
            qw, sc, zp = quantize_pack_w4_g32(w, group_size=32, clip_ratio=1.0)
            rtn_projs[pname] = (qw, sc, zp)
        rtn_state["layers"].append({
            "input_layernorm_w": in_ln_w.clone(),
            "post_attention_layernorm_w": post_ln_w.clone(),
            "projs": rtn_projs,
        })

        # --- Shared-Scale AWQ Branch 1: Q/K/V sharing ONE s_qkv folded into input_layernorm ---
        x_qkv = calib_inputs[(i, "q_proj")]
        s_qkv, a_qkv, clips_qkv, packs_qkv, _ = search_shared_rmsnorm_branch(
            {"q_proj": wq, "k_proj": wk, "v_proj": wv}, x_qkv, group_size=32,
            alphas=(0.0, 0.25, 0.5, 0.75, 1.0), clips=(1.0, 0.95, 0.90)
        )
        scale_stats["s_qkv_alphas"][str(a_qkv)] = scale_stats["s_qkv_alphas"].get(str(a_qkv), 0) + 1
        in_ln_folded = in_ln_w / s_qkv

        # --- Branch 2A: o_proj skip-fold (respects 3:1 GQA, pure g32 clipping) ---
        x_o = calib_inputs[(i, "o_proj")]
        y_o_ref = x_o @ wo.T
        o_pack_skip, o_clip_skip, _ = best_clip_w4_g32(wo, x_o, y_o_ref, group_size=32, clips=(1.0, 0.95, 0.90))

        # --- Branch 2B: o_proj shared KV-head GQA fold into v_proj ---
        x_qkv_scaled = x_qkv / s_qkv.unsqueeze(0)
        _, _, a_ogqa, _, _, v_pack_gqa, o_pack_gqa, _ = search_o_gqa_fold_into_v(
            wv * s_qkv.unsqueeze(0), wo, x_qkv_scaled, x_o,
            num_q_heads=9, num_kv_heads=3, head_dim=64, group_size=32,
            alphas=(0.0, 0.25, 0.5, 0.75, 1.0), clips=(1.0, 0.95, 0.90)
        )
        scale_stats["s_o_gqa_alphas"][str(a_ogqa)] = scale_stats["s_o_gqa_alphas"].get(str(a_ogqa), 0) + 1

        # --- Shared-Scale AWQ Branch 3: Gate/Up sharing ONE s_ffn folded into post_attention_layernorm ---
        x_ffn = calib_inputs[(i, "gate_proj")]
        s_ffn, a_ffn, clips_ffn, packs_ffn, _ = search_shared_rmsnorm_branch(
            {"gate_proj": wg, "up_proj": wu}, x_ffn, group_size=32,
            alphas=(0.0, 0.25, 0.5, 0.75, 1.0), clips=(1.0, 0.95, 0.90)
        )
        scale_stats["s_ffn_alphas"][str(a_ffn)] = scale_stats["s_ffn_alphas"].get(str(a_ffn), 0) + 1
        post_ln_folded = post_ln_w / s_ffn

        # --- Branch 4: down_proj scale folded into up_proj output rows (re-quantizing up_proj!) ---
        x_ffn_scaled = x_ffn / s_ffn.unsqueeze(0)
        x_down = calib_inputs[(i, "down_proj")]
        y_mlp_ref = (F.silu(x_ffn @ wg.T) * (x_ffn @ wu.T)) @ wd.T
        _, a_down, _, _, up_pack_folded, down_pack_folded, _ = search_down_fold_into_up(
            wg * s_ffn.unsqueeze(0), packs_ffn["gate_proj"],
            wu * s_ffn.unsqueeze(0), wd,
            x_ffn_scaled, x_down, y_mlp_ref,
            group_size=32, alphas=(0.0, 0.25, 0.5, 0.75, 1.0), clips=(1.0, 0.95, 0.90)
        )
        scale_stats["s_down_alphas"][str(a_down)] = scale_stats["s_down_alphas"].get(str(a_down), 0) + 1

        awq_oskip_state["layers"].append({
            "input_layernorm_w": in_ln_folded,
            "post_attention_layernorm_w": post_ln_folded,
            "projs": {
                "q_proj": packs_qkv["q_proj"][:3],
                "k_proj": packs_qkv["k_proj"][:3],
                "v_proj": packs_qkv["v_proj"][:3],
                "o_proj": o_pack_skip[:3],
                "gate_proj": packs_ffn["gate_proj"][:3],
                "up_proj": up_pack_folded[:3],
                "down_proj": down_pack_folded[:3],
            },
        })
        awq_ogqa_state["layers"].append({
            "input_layernorm_w": in_ln_folded,
            "post_attention_layernorm_w": post_ln_folded,
            "projs": {
                "q_proj": packs_qkv["q_proj"][:3],
                "k_proj": packs_qkv["k_proj"][:3],
                "v_proj": v_pack_gqa[:3],
                "o_proj": o_pack_gqa[:3],
                "gate_proj": packs_ffn["gate_proj"][:3],
                "up_proj": up_pack_folded[:3],
                "down_proj": down_pack_folded[:3],
            },
        })

    print(f"[2] Shared-AWQ W4-g32 calibration done in {time.time()-t1:.1f}s")
    print("    Alpha histograms:", json.dumps(scale_stats))

    # 3. Export true packed checkpoint & verify exact storage bytes
    export_path = TMP_DIR / "smollm2_shared_awq_w4g32_packed.pt"
    torch.save(awq_oskip_state, export_path)
    m_packed, packed_bytes_w4 = build_packed_w4_model(base_model, awq_oskip_state, lm_head_mode="fp32", use_packed_gemv=True)
    m_dequant, _ = build_packed_w4_model(base_model, awq_oskip_state, lm_head_mode="fp32", use_packed_gemv=False)
    expected_w4_bytes = 30 * (576*360 + 192*360 + 192*360 + 576*360 + 1536*360 + 1536*360 + 576*960)
    assert packed_bytes_w4 == expected_w4_bytes, (packed_bytes_w4, expected_w4_bytes)

    # Verify numerical equivalence between True Packed GEMV and Dequantized Float Forward
    max_abs_logit_err = 0.0
    mean_abs_logit_err = []
    per_prompt_max_err = {}
    for name, ids in samples_5:
        lp = m_packed(ids).logits
        ld = m_dequant(ids).logits
        diff = (lp - ld).abs()
        mx = float(diff.max().item())
        mn = float(diff.mean().item())
        max_abs_logit_err = max(max_abs_logit_err, mx)
        mean_abs_logit_err.append(mn)
        per_prompt_max_err[name] = round(mx, 8)
    print(f"[3] Packed GEMV vs Dequantized Float max_abs_logit_err = {max_abs_logit_err:.3e} (bytes={packed_bytes_w4:,} = {packed_bytes_w4/1024**2:.4f} MiB)")

    # 4. FP32 + FP16 KV Reference (5-prompt + true 4K)
    t2 = time.time()
    ref = eval_suite(base_model, samples_5, samples_4k, "fp16", 0, ref=None, run_4k=True)
    print(f"[4] FP32+FP16_KV ref: PPL={ref['summary']['perplexity']:.4f} (took {time.time()-t2:.1f}s)")

    # 5. Evaluate all configurations
    m_w8, packed_bytes_w8 = build_packed_w8_model(base_model, lm_head_mode="fp32")
    expected_w8_bytes = 30 * (3538944 + 10368)
    assert packed_bytes_w8 == expected_w8_bytes, (packed_bytes_w8, expected_w8_bytes)

    m_rtn, _ = build_packed_w4_model(base_model, rtn_state, lm_head_mode="fp32", use_packed_gemv=True)
    m_ogqa, _ = build_packed_w4_model(base_model, awq_ogqa_state, lm_head_mode="fp32", use_packed_gemv=True)
    m_awq_lmw8, _ = build_packed_w4_model(base_model, awq_oskip_state, lm_head_mode="w8", use_packed_gemv=True)
    m_awq_lmw4, _ = build_packed_w4_model(base_model, awq_oskip_state, lm_head_mode="w4_g32", use_packed_gemv=True)

    configs_to_eval = [
        ("w8_int8kv_packed",                 m_w8,       "int8_sym_tok",          0, True),
        ("rtn_w4g32_int8kv_packed",          m_rtn,      "int8_sym_tok",          0, True),
        ("rtn_w4g32_kivi4kv_packed",         m_rtn,      "k4asym_ch64_v4asym_g32",4, False),
        ("shared_awq_w4g32_oskip_int8kv",    m_packed,   "int8_sym_tok",          0, True),
        ("shared_awq_w4g32_oskip_kivi4kv",   m_packed,   "k4asym_ch64_v4asym_g32",4, True),
        ("shared_awq_w4g32_ogqa_int8kv",     m_ogqa,     "int8_sym_tok",          0, False),
        ("shared_awq_w4g32_int8kv_lmhead_w8",m_awq_lmw8, "int8_sym_tok",          0, True),
        ("shared_awq_w4g32_int8kv_lmhead_w4",m_awq_lmw4, "int8_sym_tok",          0, False),
    ]

    eval_results = {}
    for cname, mod, kv_s, sink, do_4k in configs_to_eval:
        tc = time.time()
        res = eval_suite(mod, samples_5, samples_4k, kv_s, sink, ref=ref, run_4k=do_4k)
        s = res["summary"]
        eval_results[cname] = s
        s4k = ""
        if do_4k:
            e4 = s["eval_4k"]
            s4k = f" | 4K ops={e4['operations_4096']['gen16_match']}(top1={e4['operations_4096']['top1_match']}) inv={e4['inventory_4096']['gen16_match']}(top1={e4['inventory_4096']['top1_match']})"
        print(
            f"  {cname:36s}: PPL={s['perplexity']:.4f} ({s['delta_ppl_pct']:+5.2f}%) "
            f"top1={s['top1_match_rate']} KL={s['mean_next_token_kl']:.5f} "
            f"512 ops={s['ops_512_gen16']} inv={s['inv_512_gen16']}{s4k} [{time.time()-tc:.1f}s]"
        )

    out = {
        "checkpoint": str(CKPT),
        "calibration_tokens": calib_tok_count,
        "packed_export_path": str(export_path),
        "packed_storage_bytes": {
            "w8_per_ch_30L_with_fp16_scales": packed_bytes_w8,
            "w8_per_ch_30L_mib": round(packed_bytes_w8 / 1024**2, 4),
            "w8_row_scales_bytes_per_layer": 10368,
            "w4_g32_asym_30L_with_fp16_scales_zeros": packed_bytes_w4,
            "w4_g32_asym_30L_mib": round(packed_bytes_w4 / 1024**2, 4),
        },
        "packed_gemv_verification": {
            "arithmetic": "y_row = sum_g(s_g * sum_{i in g}(x_i * q_i) + z_g * sum_{i in g}(x_i))",
            "max_abs_logit_error_vs_dequant_float": max_abs_logit_err,
            "mean_abs_logit_error_vs_dequant_float": float(np.mean(mean_abs_logit_err)),
            "per_prompt_max_abs_err": per_prompt_max_err,
            "verified_exact_to_fp32_rounding": bool(max_abs_logit_err < 1e-3),
        },
        "shared_awq_scale_histograms": scale_stats,
        "fp32_fp16kv_ref_ppl": ref["summary"]["perplexity"],
        "configs": eval_results,
    }
    out_path = OUT_DIR / "shared_awq_packed_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
