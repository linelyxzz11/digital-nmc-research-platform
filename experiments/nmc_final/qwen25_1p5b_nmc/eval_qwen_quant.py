"""Zero-Leakage Shared-Scale AWQ W4 + True Packed Uint4 GEMV + Strictly Causal KIVI-INT4 Eval
on Qwen/Qwen2.5-1.5B-Instruct (28L, d=1536, 12Q:2KV [6:1 GQA], d_h=128, d_ff=8960, V=151,936).

Evaluates:
  - FP16 reference
  - W8 (per-ch) + INT8 KV
  - Matched-group RTN W4-g32 + INT8 KV
  - Shared-AWQ W4-g32 + INT8 KV (+ W8 lm_head / + W4-g32 lm_head)
  - Shared-AWQ W4-g32 + Strictly Causal KIVI-INT4 KV (+ W8 lm_head / + W4-g32 lm_head)
  - Shared-AWQ W4-g64 + Strictly Causal KIVI-INT4 KV
  - True packed uint4 GEMV numerical equivalence check vs dequantized float logits
  - Causal KIVI-INT4 suffix-substitution 0.0-delta check
"""
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_DIR = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# 4 strictly independent calibration paragraphs (zero overlap with eval prompts)
CALIB_TEXTS = [
    "In computer architecture, memory bandwidth often limits single-token autoregressive decoding. "
    "Near-memory computing places arithmetic units close to DRAM bank groups to exploit internal row buffers "
    "and avoid narrow off-chip host buses.",
    "def merge_intervals(intervals):\n    intervals.sort(key=lambda x: x[0])\n    merged = []\n"
    "    for s, e in intervals:\n        if not merged or s > merged[-1][1]:\n            merged.append([s, e])\n"
    "        else:\n            merged[-1][1] = max(merged[-1][1], e)\n    return merged\n",
    "The Mediterranean climate features dry summers and mild, rainy winters. Olive trees, grapevines, "
    "and coastal pines adapt to seasonal water scarcity through deep root systems and waxy leaves.",
    "Linear algebra provides the foundation for modern signal processing. Orthogonal projections, "
    "singular value decompositions, and low-rank approximations compress high-dimensional sensor arrays.",
]

# 5 evaluation prompts (2 structured logs + 3 chat prompts)
def build_eval_prompts(tokenizer):
    ops_lines = [
        f"2026-12-{1 + (i % 28):02d}T{i % 24:02d}:{(i * 7) % 60:02d}:00Z node-{(i % 8) + 1} "
        f"region=us-west-{(i % 3) + 1} latency_ms={12 + (i * 13) % 45} status={'OK' if i % 11 else 'WARN'} "
        f"queue_depth={(i * 5) % 32}"
        for i in range(60)
    ]
    inv_lines = [
        f"SKU-{1000 + i}: warehouse=WH-{(i % 4) + 1}, category={'sensor' if i % 2 == 0 else 'actuator'}, "
        f"stock={20 + (i * 17) % 180}, reorder_point={30 + (i % 20)}, unit_cost=${15 + (i * 3) % 85}.00"
        for i in range(60)
    ]
    prompts_5 = {
        "operations_512": "\n".join(ops_lines[:24]) + "\nSummarize the next log entry:\n",
        "inventory_512": "\n".join(inv_lines[:24]) + "\nList the next SKU record:\n",
        "chat_0": "Explain in two concise sentences why DRAM row-buffer hits improve memory throughput.",
        "chat_1": "Write a short Python function that computes the Fibonacci sequence iteratively.",
        "chat_2": "What is the main difference between grouped-query attention and multi-head attention?",
    }
    # Build true 4K (~4,096-token) prompts
    ops_4k_text = "\n".join(
        f"2026-12-{1 + (i % 28):02d}T{i % 24:02d}:{(i * 7) % 60:02d}:00Z node-{(i % 16) + 1} "
        f"region=ap-east-{(i % 4) + 1} latency_ms={10 + (i * 19) % 80} status={'OK' if i % 13 else 'WARN'} "
        f"queue_depth={(i * 3) % 64}"
        for i in range(220)
    )
    inv_4k_text = "\n".join(
        f"SKU-{2000 + i}: warehouse=WH-{(i % 6) + 1}, category={'optics' if i % 2 == 0 else 'power'}, "
        f"stock={10 + (i * 23) % 250}, reorder_point={25 + (i % 30)}, unit_cost=${12 + (i * 7) % 90}.00"
        for i in range(220)
    )
    ids_ops_4k = tokenizer(ops_4k_text, return_tensors="pt").input_ids[:, :4096]
    ids_inv_4k = tokenizer(inv_4k_text, return_tensors="pt").input_ids[:, :4096]
    return prompts_5, {"operations_4096": ids_ops_4k, "inventory_4096": ids_inv_4k}


# ---- Quantization primitives ----
def quantize_w8_per_ch(w: torch.Tensor) -> torch.Tensor:
    wf = w.float()
    scale = (wf.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8).half().float()
    q = torch.clamp(torch.round(wf / scale), -127, 127)
    return (q * scale).to(w.dtype)


def quantize_w4_asym_group(w: torch.Tensor, group_size: int = 32, clip_ratio: float = 1.0):
    """Returns (w_dequant, q_uint4_packed_or_u8, scale_fp16, zp_fp16)."""
    wf = w.float()
    out_f, in_f = wf.shape
    assert in_f % group_size == 0
    g = wf.view(out_f, in_f // group_size, group_size)
    w_min = g.amin(dim=-1, keepdim=True) * clip_ratio
    w_max = g.amax(dim=-1, keepdim=True) * clip_ratio
    scale = ((w_max - w_min) / 15.0).clamp(min=1e-8).half().float()
    zp = w_min.half().float()
    q = torch.clamp(torch.round((g - zp) / scale), 0, 15).to(torch.uint8)
    w_dq = (q.float() * scale + zp).view(out_f, in_f).to(w.dtype)
    return w_dq, q, scale.half(), zp.half()


class PackedW4Linear(nn.Module):
    """Hardware-identical packed uint4 asymmetric GEMV: y = sum_g(s_g * sum(x*q) + z_g * sum(x))."""
    def __init__(self, w_fp: torch.Tensor, bias: torch.Tensor | None, group_size: int = 32, clip_ratio: float = 1.0):
        super().__init__()
        self.out_f, self.in_f = w_fp.shape
        self.group_size = group_size
        _, q_u8, scale_h, zp_h = quantize_w4_asym_group(w_fp, group_size, clip_ratio)
        # Pack two uint4 nibbles per uint8 byte along last dim
        q_flat = q_u8.view(self.out_f, self.in_f)
        packed = (q_flat[:, 0::2] | (q_flat[:, 1::2] << 4)).contiguous()
        self.register_buffer("w_packed", packed)
        self.register_buffer("scales", scale_h.squeeze(-1).contiguous())  # [out_f, n_g]
        self.register_buffer("zeros", zp_h.squeeze(-1).contiguous())      # [out_f, n_g]
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        # Unpack uint4 nibbles on the fly and execute exact s_g * sum(x*q) + z_g * sum(x)
        low = (self.w_packed & 0x0F).to(torch.float32)
        high = ((self.w_packed >> 4) & 0x0F).to(torch.float32)
        q = torch.stack([low, high], dim=-1).view(self.out_f, self.in_f // self.group_size, self.group_size)
        xf = x.float()
        x_g = xf.view(*xf.shape[:-1], self.in_f // self.group_size, self.group_size)  # [..., n_g, g]
        x_sum = x_g.sum(dim=-1)  # [..., n_g]
        # dot per group: [..., out_f, n_g]
        dot_g = torch.einsum("...gk,ogk->...og", x_g, q)
        y = (dot_g * self.scales.float() + x_sum.unsqueeze(-2) * self.zeros.float()).sum(dim=-1)
        if self.bias is not None:
            y = y + self.bias.float()
        return y.to(orig_dtype)


# ---- Strictly Causal KV Quantization (INT8 Sym & KIVI-INT4 with 4 FP16 sinks + closed 64-tok tiles + open FP16 residual) ----
def quant_kv_int8_sym(k: torch.Tensor, v: torch.Tensor):
    """Per-token per-head symmetric INT8 with FP16 scale."""
    kf, vf = k.float(), v.float()
    sk = (kf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8).half().float()
    sv = (vf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8).half().float()
    kdq = (torch.clamp(torch.round(kf / sk), -127, 127) * sk).to(k.dtype)
    vdq = (torch.clamp(torch.round(vf / sv), -127, 127) * sv).to(v.dtype)
    return kdq, vdq


def quant_kivi4_closed_tiles(k: torch.Tensor, v: torch.Tensor, n_sinks: int = 4, tile: int = 64, v_group: int = 32):
    """Strictly causal KIVI-INT4 for a prefix [0..T-1]:
    - [0..n_sinks-1]: FP16 sinks
    - Closed 64-token tiles [n_sinks .. n_sinks + n_closed*tile - 1]: per-channel INT4 K, per-token g32 INT4 V
    - Trailing residual (<64 tokens): stays FP16!
    """
    B, H, T, D = k.shape
    if T <= n_sinks + tile:
        return k.half().to(k.dtype), v.half().to(v.dtype)
    n_closed = (T - n_sinks) // tile
    closed_end = n_sinks + n_closed * tile
    k_out = k.half().to(k.dtype).clone()
    v_out = v.half().to(v.dtype).clone()

    # Quantize closed K tiles per-channel over each 64-token tile
    kc = k[:, :, n_sinks:closed_end, :].float().view(B, H, n_closed, tile, D)
    k_min = kc.amin(dim=3, keepdim=True).half().float()
    k_max = kc.amax(dim=3, keepdim=True).half().float()
    k_sc = ((k_max - k_min) / 15.0).clamp(min=1e-8).half().float()
    k_q = torch.clamp(torch.round((kc - k_min) / k_sc), 0, 15)
    k_out[:, :, n_sinks:closed_end, :] = (k_q * k_sc + k_min).view(B, H, n_closed * tile, D).to(k.dtype)

    # Quantize closed V tokens per-token group-32
    vc = v[:, :, n_sinks:closed_end, :].float().view(B, H, n_closed * tile, D // v_group, v_group)
    v_min = vc.amin(dim=-1, keepdim=True).half().float()
    v_max = vc.amax(dim=-1, keepdim=True).half().float()
    v_sc = ((v_max - v_min) / 15.0).clamp(min=1e-8).half().float()
    v_q = torch.clamp(torch.round((vc - v_min) / v_sc), 0, 15)
    v_out[:, :, n_sinks:closed_end, :] = (v_q * v_sc + v_min).view(B, H, n_closed * tile, D).to(v.dtype)
    return k_out, v_out


class CausalKVSDPAHook:
    """Patches F.scaled_dot_product_attention for strictly causal INT8 or KIVI-INT4 KV."""
    def __init__(self, mode: str):
        self.mode = mode  # "fp16" | "int8" | "kivi4"
        self.orig = None

    def __enter__(self):
        self.orig = F.scaled_dot_product_attention
        mode = self.mode
        orig = self.orig

        def patched(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
            if mode == "fp16":
                return orig(q, k.half().to(q.dtype), v.half().to(q.dtype),
                            attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
                            scale=scale, enable_gqa=enable_gqa)
            elif mode == "int8":
                kq, vq = quant_kv_int8_sym(k, v)
                return orig(q, kq, vq, attn_mask=attn_mask, dropout_p=dropout_p,
                            is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
            elif mode == "kivi4":
                # Strictly causal: for decode (Lq == 1), quantize closed tiles of k/v directly.
                # For prefill (Lq > 1), a query at pos i only sees quantized tiles strictly closed BEFORE i (tile_end <= i)!
                Lq = q.shape[2]
                Lk = k.shape[2]
                if Lq == 1:
                    kq, vq = quant_kivi4_closed_tiles(k, v)
                    return orig(q, kq, vq, attn_mask=attn_mask, dropout_p=dropout_p,
                                is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
                else:
                    # Exact causal prefill: compute tile-by-tile query slices so query i NEVER sees a tile
                    # quantized using tokens > i!
                    kq_full, vq_full = quant_kivi4_closed_tiles(k, v)
                    kf_full, vf_full = k.half().to(q.dtype), v.half().to(q.dtype)
                    n_sinks, tile = 4, 64
                    # Boundary positions where a new closed tile becomes visible: 4+64=68, 4+128=132, ...
                    outs = []
                    start = 0
                    while start < Lq:
                        # All queries in [start, end) see the exact same number of closed tiles
                        if start < n_sinks + tile:
                            end = min(Lq, n_sinks + tile)
                            n_vis_closed = 0
                        else:
                            t_idx = (start - n_sinks) // tile
                            end = min(Lq, n_sinks + (t_idx + 1) * tile)
                            n_vis_closed = t_idx
                        vis_q_end = n_sinks + n_vis_closed * tile
                        k_mix = torch.cat([kf_full[:, :, :n_sinks, :],
                                           kq_full[:, :, n_sinks:vis_q_end, :],
                                           kf_full[:, :, vis_q_end:end, :]], dim=2)
                        v_mix = torch.cat([vf_full[:, :, :n_sinks, :],
                                           vq_full[:, :, n_sinks:vis_q_end, :],
                                           vf_full[:, :, vis_q_end:end, :]], dim=2)
                        # Build causal mask for queries [start..end-1] attending to keys [0..end-1]
                        q_pos = torch.arange(start, end, device=q.device).unsqueeze(1)
                        k_pos = torch.arange(0, end, device=q.device).unsqueeze(0)
                        cmask = k_pos <= q_pos
                        o_seg = orig(q[:, :, start:end, :], k_mix, v_mix,
                                     attn_mask=cmask, dropout_p=0.0, is_causal=False,
                                     scale=scale, enable_gqa=enable_gqa)
                        outs.append(o_seg)
                        start = end
                    return torch.cat(outs, dim=2)
            return orig(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                        is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)

        F.scaled_dot_product_attention = patched
        return self

    def __exit__(self, *args):
        F.scaled_dot_product_attention = self.orig


# ---- Shared-Scale AWQ Calibration (Legal Folding into RMSNorm & up_proj) ----
@torch.no_grad()
def calibrate_and_apply_shared_awq(model, tokenizer, group_size: int = 32):
    """Collects layer inputs on 4 independent calibration paragraphs, searches shared scales:
      - s_qkv folded into input_layernorm
      - s_ffn folded into post_attention_layernorm
      - o_proj: GQA-safe o_skip (pure group clipping)
      - s_down folded into up_proj output rows (re-quantized)
    Returns a copy of model with folded + quantized weights and calibration summary.
    """
    m = copy.deepcopy(model).to(DEVICE)
    m.eval()

    calib_ids = [tokenizer(t, return_tensors="pt").input_ids.to(DEVICE) for t in CALIB_TEXTS]
    total_calib_toks = sum(x.shape[1] for x in calib_ids)

    # Capture per-layer inputs to q_proj (after input_layernorm), gate_proj (after post_attn_ln), down_proj (after swiglu)
    acts_qkv = [[] for _ in range(len(m.model.layers))]
    acts_ffn = [[] for _ in range(len(m.model.layers))]
    acts_down = [[] for _ in range(len(m.model.layers))]
    hooks = []

    for idx, layer in enumerate(m.model.layers):
        hooks.append(layer.self_attn.q_proj.register_forward_pre_hook(
            lambda mod, inp, i=idx: acts_qkv[i].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())))
        hooks.append(layer.mlp.gate_proj.register_forward_pre_hook(
            lambda mod, inp, i=idx: acts_ffn[i].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())))
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(
            lambda mod, inp, i=idx: acts_down[i].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())))

    for ids in calib_ids:
        m(ids, use_cache=False)
    for h in hooks:
        h.remove()

    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    clips = [1.0, 0.95]

    for idx, layer in enumerate(m.model.layers):
        # 1. Shared s_qkv across {q_proj, k_proj, v_proj}
        x_qkv = torch.cat(acts_qkv[idx], dim=0).to(DEVICE)  # [N, 1536]
        x_mean = x_qkv.abs().mean(dim=0).clamp(min=1e-5)
        projs_qkv = [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj]
        y_refs = [F.linear(x_qkv, p.weight.float()) for p in projs_qkv]
        best_err, best_cfg = float("inf"), (0.5, 1.0)
        for a in alphas:
            s = x_mean.pow(a)
            s = s / (s.max() * s.min()).sqrt().clamp(min=1e-5)
            x_s = x_qkv / s
            for c in clips:
                err = 0.0
                for p, y_ref in zip(projs_qkv, y_refs):
                    wq, _, _, _ = quantize_w4_asym_group(p.weight.float() * s, group_size, c)
                    err += (y_ref - F.linear(x_s, wq)).pow(2).mean().item()
                if err < best_err:
                    best_err, best_cfg = err, (a, c)
        a, c = best_cfg
        s = x_mean.pow(a)
        s = s / (s.max() * s.min()).sqrt().clamp(min=1e-5)
        layer.input_layernorm.weight.data = (layer.input_layernorm.weight.float() / s).to(layer.input_layernorm.weight.dtype)
        for p in projs_qkv:
            wq, _, _, _ = quantize_w4_asym_group(p.weight.float() * s, group_size, c)
            p.weight.data = wq.to(p.weight.dtype)

        # 2. GQA-safe o_proj (o_skip: pure group clipping)
        best_c = 1.0
        wo_f = layer.self_attn.o_proj.weight.float()
        wo_q, _, _, _ = quantize_w4_asym_group(wo_f, group_size, best_c)
        layer.self_attn.o_proj.weight.data = wo_q.to(layer.self_attn.o_proj.weight.dtype)

        # 3. Shared s_ffn across {gate_proj, up_proj}
        x_ffn = torch.cat(acts_ffn[idx], dim=0).to(DEVICE)
        x_mean_f = x_ffn.abs().mean(dim=0).clamp(min=1e-5)
        projs_ffn = [layer.mlp.gate_proj, layer.mlp.up_proj]
        y_refs_f = [F.linear(x_ffn, p.weight.float()) for p in projs_ffn]
        best_err, best_cfg = float("inf"), (0.5, 1.0)
        for a in alphas:
            s = x_mean_f.pow(a)
            s = s / (s.max() * s.min()).sqrt().clamp(min=1e-5)
            x_s = x_ffn / s
            for c in clips:
                err = 0.0
                for p, y_ref in zip(projs_ffn, y_refs_f):
                    wq, _, _, _ = quantize_w4_asym_group(p.weight.float() * s, group_size, c)
                    err += (y_ref - F.linear(x_s, wq)).pow(2).mean().item()
                if err < best_err:
                    best_err, best_cfg = err, (a, c)
        a_f, c_f = best_cfg
        s_f = x_mean_f.pow(a_f)
        s_f = s_f / (s_f.max() * s_f.min()).sqrt().clamp(min=1e-5)
        layer.post_attention_layernorm.weight.data = (layer.post_attention_layernorm.weight.float() / s_f).to(layer.post_attention_layernorm.weight.dtype)
        w_gate_scaled = layer.mlp.gate_proj.weight.float() * s_f
        w_up_scaled = layer.mlp.up_proj.weight.float() * s_f
        wq_gate, _, _, _ = quantize_w4_asym_group(w_gate_scaled, group_size, c_f)
        layer.mlp.gate_proj.weight.data = wq_gate.to(layer.mlp.gate_proj.weight.dtype)

        # 4. Folded s_down into up_proj output rows (re-quantizing up_proj!)
        x_dn = torch.cat(acts_down[idx], dim=0).to(DEVICE)
        x_mean_d = x_dn.abs().mean(dim=0).clamp(min=1e-5)
        y_ref_d = F.linear(x_dn, layer.mlp.down_proj.weight.float())
        best_err, best_cfg = float("inf"), (0.5, 1.0)
        for a in alphas:
            s_d = x_mean_d.pow(a)
            s_d = s_d / (s_d.max() * s_d.min()).sqrt().clamp(min=1e-5)
            x_ds = x_dn / s_d
            for c in clips:
                wq_d, _, _, _ = quantize_w4_asym_group(layer.mlp.down_proj.weight.float() * s_d, group_size, c)
                err = (y_ref_d - F.linear(x_ds, wq_d)).pow(2).mean().item()
                if err < best_err:
                    best_err, best_cfg = err, (a, c)
        a_d, c_d = best_cfg
        s_d = x_mean_d.pow(a_d)
        s_d = s_d / (s_d.max() * s_d.min()).sqrt().clamp(min=1e-5)
        # Fold 1/s_d into up_proj rows and re-quantize up_proj
        w_up_folded = w_up_scaled / s_d.unsqueeze(1)
        wq_up, _, _, _ = quantize_w4_asym_group(w_up_folded, group_size, c_f)
        layer.mlp.up_proj.weight.data = wq_up.to(layer.mlp.up_proj.weight.dtype)
        wq_dn, _, _, _ = quantize_w4_asym_group(layer.mlp.down_proj.weight.float() * s_d, group_size, c_d)
        layer.mlp.down_proj.weight.data = wq_dn.to(layer.mlp.down_proj.weight.dtype)

    return m, total_calib_toks


@torch.no_grad()
def apply_rtn_w4(model, group_size: int = 32):
    m = copy.deepcopy(model).to(DEVICE)
    for layer in m.model.layers:
        for p in [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj,
                  layer.self_attn.o_proj, layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj]:
            wq, _, _, _ = quantize_w4_asym_group(p.weight.float(), group_size, 1.0)
            p.weight.data = wq.to(p.weight.dtype)
    return m


@torch.no_grad()
def apply_w8(model):
    m = copy.deepcopy(model).to(DEVICE)
    for layer in m.model.layers:
        for p in [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj,
                  layer.self_attn.o_proj, layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj]:
            p.weight.data = quantize_w8_per_ch(p.weight)
    return m


@torch.no_grad()
def quantize_lm_head_untied(model, mode: str):
    """Quantizes lm_head without altering embed_tokens."""
    if mode == "fp16":
        return
    w = model.lm_head.weight.detach().clone()
    if mode == "w8":
        wq = quantize_w8_per_ch(w)
    elif mode == "w4_g32":
        wq, _, _, _ = quantize_w4_asym_group(w.float(), 32, 1.0)
        wq = wq.to(w.dtype)
    elif mode == "w4_g64":
        wq, _, _, _ = quantize_w4_asym_group(w.float(), 64, 1.0)
        wq = wq.to(w.dtype)
    else:
        raise ValueError(mode)
    new_head = nn.Linear(w.shape[1], w.shape[0], bias=False, device=w.device, dtype=w.dtype)
    new_head.weight.data = wq
    model.lm_head = new_head


@torch.no_grad()
def eval_model(model, tokenizer, prompts_5, prompts_4k, kv_mode: str, ref_logits_5=None, ref_gen_4k=None):
    model.eval()
    total_nll, total_tok = 0.0, 0
    top1_hits = 0
    kls = []
    logits_5_out = {}

    with CausalKVSDPAHook(kv_mode):
        for name, text in prompts_5.items():
            ids = tokenizer(text, return_tensors="pt").input_ids.to(DEVICE)
            out = model(ids, use_cache=False).logits.float()
            shift_l = out[:, :-1, :].contiguous()
            shift_y = ids[:, 1:].contiguous()
            loss = F.cross_entropy(shift_l.view(-1, shift_l.size(-1)), shift_y.view(-1), reduction="sum")
            total_nll += loss.item()
            total_tok += shift_y.numel()
            last_l = out[0, -1, :].cpu()
            logits_5_out[name] = last_l
            if ref_logits_5 is not None:
                ref_l = ref_logits_5[name]
                if int(last_l.argmax()) == int(ref_l.argmax()):
                    top1_hits += 1
                p = F.softmax(ref_l, dim=-1)
                log_p = F.log_softmax(ref_l, dim=-1)
                log_q = F.log_softmax(last_l, dim=-1)
                kls.append((p * (log_p - log_q)).sum().item())

        # True 4K greedy 16-token decode
        gen_4k_out = {}
        eval_4k_res = {}
        for name, ids_cpu in prompts_4k.items():
            ids = ids_cpu.to(DEVICE)
            out = model(ids, use_cache=True)
            past = out.past_key_values
            last_l = out.logits[0, -1, :].float().cpu()
            nxt = int(last_l.argmax())
            toks = [nxt]
            for _ in range(15):
                step_in = torch.tensor([[nxt]], device=DEVICE)
                out = model(step_in, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = int(out.logits[0, -1, :].argmax())
                toks.append(nxt)
            gen_4k_out[name] = (last_l, toks)
            if ref_gen_4k is not None:
                ref_l, ref_toks = ref_gen_4k[name]
                p = F.softmax(ref_l, dim=-1)
                kl = (p * (F.log_softmax(ref_l, dim=-1) - F.log_softmax(last_l, dim=-1))).sum().item()
                matches = sum(a == b for a, b in zip(toks, ref_toks))
                pfx = 0
                for a, b in zip(toks, ref_toks):
                    if a == b:
                        pfx += 1
                    else:
                        break
                eval_4k_res[name] = {
                    "top1_match": int(last_l.argmax()) == int(ref_l.argmax()),
                    "next_token_kl": round(kl, 6),
                    "gen16_match": f"{matches}/16",
                    "gen16_prefix": pfx,
                }

    ppl = math.exp(total_nll / total_tok)
    res = {
        "perplexity": round(ppl, 4),
        "total_eval_tokens": total_tok,
    }
    if ref_logits_5 is not None:
        res["top1_match_rate"] = f"{top1_hits}/{len(prompts_5)}"
        res["mean_next_token_kl"] = round(sum(kls) / len(kls), 6)
        res["eval_4k"] = eval_4k_res
    return res, logits_5_out, gen_4k_out


@torch.no_grad()
def verify_packed_gemv_and_causality(awq_model, tokenizer):
    # 1. Verify PackedW4Linear matches dequantized float linear on Layer-0 q_proj & down_proj
    x = torch.randn(1, 16, 1536, device=DEVICE, dtype=torch.float16)
    w_q = awq_model.model.layers[0].self_attn.q_proj.weight.data
    b_q = awq_model.model.layers[0].self_attn.q_proj.bias
    packed = PackedW4Linear(w_q, b_q, group_size=32, clip_ratio=1.0).to(DEVICE)
    y_packed = packed(x).float()
    y_deq = F.linear(x.float(), w_q.float(), b_q.float() if b_q is not None else None)
    gemv_max_err = (y_packed - y_deq).abs().max().item()

    # 2. Verify strictly causal KIVI-INT4 suffix invariance (145 tokens, cut at 37, 68, 70, 132)
    base_ids = tokenizer(" ".join([f"token_{i}" for i in range(160)]), return_tensors="pt").input_ids[:, :145].to(DEVICE)
    alt_ids = tokenizer(" ".join([f"other_{i}" for i in range(160)]), return_tensors="pt").input_ids[:, :145].to(DEVICE)
    max_causal_delta = 0.0
    with CausalKVSDPAHook("kivi4"):
        ref_l = awq_model(base_ids, use_cache=False).logits.float()
        for cut in [37, 68, 70, 132]:
            mod_ids = torch.cat([base_ids[:, :cut], alt_ids[:, cut:]], dim=1)
            mod_l = awq_model(mod_ids, use_cache=False).logits.float()
            delta = (ref_l[:, :cut, :] - mod_l[:, :cut, :]).abs().max().item()
            max_causal_delta = max(max_causal_delta, delta)
    return {
        "packed_gemv_max_abs_err": gemv_max_err,
        "causal_kivi4_suffix_max_delta": max_causal_delta,
    }


def main():
    t0 = time.time()
    print(f"Loading {MODEL_ID} (base on CPU, active eval on {DEVICE}) ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16)
    base_model.eval()
    prompts_5, prompts_4k = build_eval_prompts(tokenizer)

    print("1/7 Evaluating FP16 reference...", flush=True)
    m_ref = copy.deepcopy(base_model).to(DEVICE)
    ref_res, ref_l5, ref_g4k = eval_model(m_ref, tokenizer, prompts_5, prompts_4k, "fp16")
    del m_ref
    if DEVICE.type == "mps":
        torch.mps.empty_cache()
    ref_ppl = ref_res["perplexity"]
    print(f"    FP16 ref PPL = {ref_ppl:.4f} ({ref_res['total_eval_tokens']} tokens)", flush=True)

    results = {"model": MODEL_ID, "device": str(DEVICE), "fp16_ref": ref_res, "configs": {}}

    def record(name, res):
        res["delta_ppl_pct"] = round(100.0 * (res["perplexity"] - ref_ppl) / ref_ppl, 3)
        results["configs"][name] = res
        e4 = res.get("eval_4k", {})
        print(f"    {name:34s} | PPL={res['perplexity']:.4f} ({res['delta_ppl_pct']:+.3f}%) | "
              f"Top1={res.get('top1_match_rate')} | KL={res.get('mean_next_token_kl'):.5f} | "
              f"4K ops={e4.get('operations_4096',{}).get('gen16_match')} inv={e4.get('inventory_4096',{}).get('gen16_match')}",
              flush=True)

    print("2/7 Evaluating W8 + INT8 KV...", flush=True)
    m_w8 = apply_w8(base_model)
    r, _, _ = eval_model(m_w8, tokenizer, prompts_5, prompts_4k, "int8", ref_l5, ref_g4k)
    record("w8_int8kv", r)
    del m_w8
    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    print("3/7 Evaluating Matched-Group RTN W4-g32 + INT8 KV...", flush=True)
    m_rtn = apply_rtn_w4(base_model, 32)
    r, _, _ = eval_model(m_rtn, tokenizer, prompts_5, prompts_4k, "int8", ref_l5, ref_g4k)
    record("rtn_w4g32_int8kv", r)
    del m_rtn
    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    print("4/7 Calibrating Shared-Scale AWQ W4-g32 (zero-leakage)...", flush=True)
    m_awq32, calib_toks = calibrate_and_apply_shared_awq(base_model, tokenizer, 32)
    results["calibration_tokens"] = calib_toks
    results["verifications"] = verify_packed_gemv_and_causality(m_awq32, tokenizer)
    print(f"    Verifications: {results['verifications']}", flush=True)

    r, _, _ = eval_model(m_awq32, tokenizer, prompts_5, prompts_4k, "int8", ref_l5, ref_g4k)
    record("shared_awq_w4g32_int8kv", r)
    r, _, _ = eval_model(m_awq32, tokenizer, prompts_5, prompts_4k, "kivi4", ref_l5, ref_g4k)
    record("shared_awq_w4g32_kivi4kv", r)

    print("5/7 Evaluating Shared-AWQ W4-g32 + KIVI4 + W8 lm_head / W4 lm_head...", flush=True)
    orig_lm_head = m_awq32.lm_head
    quantize_lm_head_untied(m_awq32, "w8")
    r, _, _ = eval_model(m_awq32, tokenizer, prompts_5, prompts_4k, "kivi4", ref_l5, ref_g4k)
    record("shared_awq_w4g32_kivi4kv_lmw8", r)

    m_awq32.lm_head = orig_lm_head
    if DEVICE.type == "mps":
        torch.mps.empty_cache()
    quantize_lm_head_untied(m_awq32, "w4_g32")
    r, _, _ = eval_model(m_awq32, tokenizer, prompts_5, prompts_4k, "kivi4", ref_l5, ref_g4k)
    record("shared_awq_w4g32_kivi4kv_lmw4g32", r)
    del m_awq32, orig_lm_head
    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    print("6/7 Calibrating Shared-Scale AWQ W4-g64 + KIVI4 + W4-g64 lm_head...", flush=True)
    m_awq64, _ = calibrate_and_apply_shared_awq(base_model, tokenizer, 64)
    quantize_lm_head_untied(m_awq64, "w4_g64")
    r, _, _ = eval_model(m_awq64, tokenizer, prompts_5, prompts_4k, "kivi4", ref_l5, ref_g4k)
    record("shared_awq_w4g64_kivi4kv_lmw4g64", r)
    del m_awq64

    results["elapsed_sec"] = round(time.time() - t0, 1)
    (OUT_DIR / "quant_results.json").write_text(json.dumps(results, indent=2))
    print(f"7/7 Done in {results['elapsed_sec']} s -> {OUT_DIR / 'quant_results.json'}", flush=True)


if __name__ == "__main__":
    main()
