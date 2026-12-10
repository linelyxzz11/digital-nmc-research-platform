"""
Compare strictly causal Dense KIVI-INT4 vs same-byte-budget FP16 Sparse Top-K baselines
on pinned SmolLM2-135M-Instruct (4K operations/inventory + 5-prompt PPL corpus).

Fixes Codex B2 (strictly causal KIVI-INT4 with 64-token FP16 residual buffer + prefix invariance
check) and M3 (exact K-tile metadata & residual buffer SRAM accounting).
"""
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

ROOT = Path(__file__).resolve().parents[3]
CKPT = Path("/tmp/smollm2-multilayer.KfKnRG")
OUT_DIR = ROOT / "external_cmp/sparse_vs_kivi4/accuracy"

sys.path.insert(0, str(ROOT / "baselines/kv_attention_sw"))
from benchmark import REVISION, context_ids, dense_reference, operands  # noqa: E402

sys.path.insert(0, str(ROOT / "kv_quant"))
from eval_kv_quant import apply_scheme, kl_divergence, quant_asym_per_token, quant_sym_per_token  # noqa: E402

PAST = 4096
WARM_TOTAL = 341
SINK_TOKENS = 4
RECENT_WARM = WARM_TOTAL - SINK_TOKENS  # 337
PAGE_SIZE = 16
TILE_SIZE = 64


def softmax_np(x):
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def apply_kivi4_causal(k, v, sink_fp16=4, tile=64):
    """
    Strictly causal KIVI-INT4 (matching KIVI §4.2):
    - Tokens [0 .. sink_fp16-1]: kept in FP16 (warm attention sinks).
    - Full closed 64-token tiles [sink_fp16 + m*64 .. sink_fp16 + (m+1)*64 - 1]:
      K quantized per-channel asymmetric INT4 over the closed 64-token tile;
      V quantized per-token group-32 asymmetric INT4.
    - Trailing incomplete residual buffer (< 64 tokens): kept in FP16 until the
      64th token of the tile arrives -> ZERO future-token leakage!
    """
    H, T, D = k.shape
    kq = k.copy()
    vq = v.copy()
    n_after_sink = max(0, T - sink_fp16)
    n_full_tiles = n_after_sink // tile
    if n_full_tiles == 0:
        return kq, vq
    q_end = sink_fp16 + n_full_tiles * tile
    # K: per-channel asymmetric INT4 over each closed 64-token tile
    for start in range(sink_fp16, q_end, tile):
        blk = k[:, start:start + tile, :]
        xmin = np.min(blk, axis=1, keepdims=True)
        xmax = np.max(blk, axis=1, keepdims=True)
        sc = np.maximum(((xmax - xmin) / 15.0).astype(np.float16).astype(np.float32), 1e-6)
        zp = xmin.astype(np.float16).astype(np.float32)
        q = np.clip(np.rint((blk - zp) / sc), 0, 15)
        kq[:, start:start + tile, :] = q * sc + zp
    # V: per-token group-32 asymmetric INT4 on closed tiles (residual stays FP16)
    vq[:, sink_fp16:q_end, :] = quant_asym_per_token(v[:, sink_fp16:q_end, :], 4, group_size=32)
    return kq, vq


def causal_kivi4_sdpa_parallel(module, query, key, value, mask, scaling=0.125, **kwargs):
    """
    Strictly causal KIVI-INT4 attention for parallel prefill/PPL forward passes (q_len >= 1):
    For each query position t, keys in closed 64-token tiles (tile_end <= t) use quantized K/V,
    while sinks [0..3] and keys in the current open residual tile (t - rem .. t) use FP16 K/V.
    Guarantees exact prefix invariance (zero future-token leakage).
    """
    B, H_q, Q_len, D = query.shape
    H_kv = key.shape[1]
    T = key.shape[2]
    assert B == 1 and Q_len == T
    k_fp = key[0].detach().to(torch.float16).to(torch.float32).cpu().numpy()
    v_fp = value[0].detach().to(torch.float16).to(torch.float32).cpu().numpy()
    kq, vq = apply_kivi4_causal(k_fp, v_fp, sink_fp16=SINK_TOKENS, tile=TILE_SIZE)

    # Expand GQA (3 -> 9) in float32
    q_np = query[0].detach().float().cpu().numpy().reshape(H_kv, H_q // H_kv, T, D)
    # Scores against FP16 keys and against quantized keys
    sc_fp = np.einsum("hgtd,hkd->hgtk", q_np, k_fp) * scaling
    sc_q  = np.einsum("hgtd,hkd->hgtk", q_np, kq) * scaling

    # Build strict causal mask + closed-tile selector (T, T):
    # key j is quantized for query t iff j >= SINK_TOKENS and tile_end(j) <= t
    t_idx = np.arange(T)[:, None]
    j_idx = np.arange(T)[None, :]
    causal = j_idx <= t_idx
    tile_end = SINK_TOKENS + (((j_idx - SINK_TOKENS) // TILE_SIZE) + 1) * TILE_SIZE
    use_q = (j_idx >= SINK_TOKENS) & (tile_end <= t_idx)

    sc = np.where(use_q[None, None, :, :], sc_q, sc_fp)
    sc = np.where(causal[None, None, :, :], sc, -1e9)
    w = softmax_np(sc)  # (H_kv, G, T, T)
    w_q  = np.where(use_q[None, None, :, :], w, 0.0)
    w_fp = np.where(use_q[None, None, :, :], 0.0, w)
    out = np.einsum("hgtk,hkd->hgtd", w_q, vq) + np.einsum("hgtk,hkd->hgtd", w_fp, v_fp)
    out_t = torch.from_numpy(out.reshape(1, H_q, T, D)).transpose(1, 2).to(query.dtype)
    return out_t, None


@torch.inference_mode()
def verify_prefix_invariance(model, tokenizer):
    """Codex B2 check: compare logits at pos 37 (open tile) & pos 70 (closed tile) vs 128-token pass."""
    ids_128 = context_ids(tokenizer, 128, "operations")
    ids_37 = ids_128[:, :38]  # positions 0..37 -> last position is index 37
    ids_71 = ids_128[:, :71]  # positions 0..70 -> last position is index 70
    with patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": causal_kivi4_sdpa_parallel}):
        out_128 = model(ids_128).logits[0]
        out_37 = model(ids_37).logits[0, 37]
        out_70 = model(ids_71).logits[0, 70]
    delta_37 = float(torch.max(torch.abs(out_37 - out_128[37])).item())
    delta_70 = float(torch.max(torch.abs(out_70 - out_128[70])).item())
    print(f"[Prefix Invariance Check] pos37 max_logit_delta={delta_37:.3e}, pos70 max_logit_delta={delta_70:.3e}", flush=True)
    assert delta_37 < 1e-2 and delta_70 < 1e-2, f"Prefix invariance violated: {delta_37}, {delta_70}"
    return dict(pos37_max_logit_delta=delta_37, pos70_max_logit_delta=delta_70, passed=True)


def quest_page_scores(q, k_cold):
    H_kv, N, D = k_cold.shape
    num_pages = (N + PAGE_SIZE - 1) // PAGE_SIZE
    pad = num_pages * PAGE_SIZE - N
    kp = np.pad(k_cold, ((0, 0), (0, pad), (0, 0)), mode="edge") if pad > 0 else k_cold
    kp = kp.reshape(H_kv, num_pages, PAGE_SIZE, D)
    kmin = kp.min(axis=2)
    kmax = kp.max(axis=2)
    p1 = q[:, :, None, :] * kmin[:, None, :, :]
    p2 = q[:, :, None, :] * kmax[:, None, :, :]
    return np.maximum(p1, p2).sum(axis=-1) * 0.125, num_pages


def sparse_attention_decode(q_np, k_np, v_np, scaling, mode, budget_k, h2o_layer_scores=None):
    H_kv, T, D = k_np.shape
    cold_start = SINK_TOKENS
    cold_end = max(cold_start, T - 1 - RECENT_WARM)
    num_cold = cold_end - cold_start

    scores = (q_np @ k_np.swapaxes(1, 2)) * scaling
    if num_cold <= budget_k or mode == "fp16_dense":
        w = softmax_np(scores)
        return (w @ v_np).reshape(-1, D)

    mask = np.ones((H_kv, 3, T), dtype=bool)
    mask[:, :, cold_start:cold_end] = False

    if mode == "oracle_token_shared":
        w_full = softmax_np(scores)[:, :, cold_start:cold_end]
        imp = w_full.max(axis=(0, 1))
        top = np.argpartition(imp, -budget_k)[-budget_k:] + cold_start
        mask[:, :, top] = True
    elif mode == "oracle_per_kvhead":
        w_full = softmax_np(scores)[:, :, cold_start:cold_end]
        for kv_h in range(H_kv):
            imp = w_full[kv_h].max(axis=0)
            top = np.argpartition(imp, -budget_k)[-budget_k:] + cold_start
            mask[kv_h, :, top] = True
    elif mode == "oracle_per_qhead":
        w_full = softmax_np(scores)[:, :, cold_start:cold_end]
        for kv_h in range(H_kv):
            for q_s in range(3):
                imp = w_full[kv_h, q_s]
                top = np.argpartition(imp, -budget_k)[-budget_k:] + cold_start
                mask[kv_h, q_s, top] = True
    elif mode == "quest_page16_shared":
        k_cold = k_np[:, cold_start:cold_end, :]
        q_pg, num_pages = quest_page_scores(q_np, k_cold)
        P = min(num_pages, budget_k)
        imp = q_pg.max(axis=(0, 1))
        top_p = np.argpartition(imp, -P)[-P:]
        for p in top_p:
            s = cold_start + int(p) * PAGE_SIZE
            e = min(cold_end, s + PAGE_SIZE)
            mask[:, :, s:e] = True
    elif mode == "quest_page16_per_kvhead":
        k_cold = k_np[:, cold_start:cold_end, :]
        q_pg, num_pages = quest_page_scores(q_np, k_cold)
        P = min(num_pages, budget_k)
        for kv_h in range(H_kv):
            imp = q_pg[kv_h].max(axis=0)
            top_p = np.argpartition(imp, -P)[-P:]
            for p in top_p:
                s = cold_start + int(p) * PAGE_SIZE
                e = min(cold_end, s + PAGE_SIZE)
                mask[kv_h, :, s:e] = True
    elif mode == "h2o_heavy_hitter_shared":
        imp = h2o_layer_scores.max(axis=(0, 1))[:num_cold]
        top = np.argpartition(imp, -budget_k)[-budget_k:] + cold_start
        mask[:, :, top] = True
    elif mode == "h2o_heavy_hitter_per_kvhead":
        for kv_h in range(H_kv):
            imp = h2o_layer_scores[kv_h].max(axis=0)[:num_cold]
            top = np.argpartition(imp, -budget_k)[-budget_k:] + cold_start
            mask[kv_h, :, top] = True
    else:
        raise ValueError(mode)

    masked_scores = np.where(mask, scores, -1e9)
    w = softmax_np(masked_scores)
    return (w @ v_np).reshape(-1, D)


METHODS = [
    dict(id="fp16_dense",           kind="dense",  scheme="fp16",               budget=3755, cold_bursts=45060, label="FP16 Dense (oracle ref)"),
    dict(id="kivi4_causal_dense",   kind="dense",  scheme="kivi4_causal",       budget=3108, cold_bursts=11090, label="Dense Causal KIVI-INT4 (228 B/tok + 64-tok FP16 residual, 11,090 bursts)"),
    dict(id="int8_dense",           kind="dense",  scheme="int8_sym_tok",       budget=3435, cold_bursts=21255, label="Dense INT8 Sym (396 B/tok, 21,255 bursts)"),
    dict(id="oracle_shared_k878",   kind="sparse", mode="oracle_token_shared",  budget=878,  cold_bursts=10536, label="Oracle Top-K Shared (878 tok, byte-matched)"),
    dict(id="oracle_shared_k939",   kind="sparse", mode="oracle_token_shared",  budget=939,  cold_bursts=11268, label="Oracle Top-K Shared (939 tok, 25%)"),
    dict(id="oracle_kvhead_k878",   kind="sparse", mode="oracle_per_kvhead",    budget=878,  cold_bursts=10536, label="Oracle Top-K Per-KV-Head (878 tok)"),
    dict(id="oracle_qhead_k878",    kind="sparse", mode="oracle_per_qhead",     budget=878,  cold_bursts=10536, label="Oracle Top-K Per-Q-Head (878 tok, GQA union)"),
    dict(id="oracle_qhead_k939",    kind="sparse", mode="oracle_per_qhead",     budget=939,  cold_bursts=11268, label="Oracle Top-K Per-Q-Head (939 tok, 25%)"),
    dict(id="quest_p55_shared",     kind="sparse", mode="quest_page16_shared",  budget=55,   cold_bursts=13380, label="Quest Page-16 Shared (55 pg=880 tok + 2,820 meta)"),
    dict(id="quest_p59_shared",     kind="sparse", mode="quest_page16_shared",  budget=59,   cold_bursts=14148, label="Quest Page-16 Shared (59 pg=944 tok + 2,820 meta)"),
    dict(id="quest_p40_metabudget", kind="sparse", mode="quest_page16_shared",  budget=40,   cold_bursts=10500, label="Quest Page-16 Shared (40 pg=640 tok, strict byte-matched w/ meta)"),
    dict(id="quest_p55_kvhead",     kind="sparse", mode="quest_page16_per_kvhead", budget=55, cold_bursts=13380, label="Quest Page-16 Per-KV-Head (55 pg=880 tok + meta)"),
    dict(id="h2o_shared_k878",      kind="sparse", mode="h2o_heavy_hitter_shared", budget=878, cold_bursts=10536, label="H2O Heavy-Hitter Shared (878 tok, byte-matched)"),
    dict(id="h2o_shared_k939",      kind="sparse", mode="h2o_heavy_hitter_shared", budget=939, cold_bursts=11268, label="H2O Heavy-Hitter Shared (939 tok, 25%)"),
    dict(id="h2o_kvhead_k878",      kind="sparse", mode="h2o_heavy_hitter_per_kvhead", budget=878, cold_bursts=10536, label="H2O Heavy-Hitter Per-KV-Head (878 tok)"),
]


def quantize_legacy_cache_dense(legacy_cache, scheme):
    out = []
    for k, v in legacy_cache:
        kn = k[0].cpu().numpy().astype(np.float16).astype(np.float32)
        vn = v[0].cpu().numpy().astype(np.float16).astype(np.float32)
        if scheme == "fp16":
            kq, vq = kn, vn
        elif scheme == "kivi4_causal":
            kq, vq = apply_kivi4_causal(kn, vn, sink_fp16=4, tile=64)
        elif scheme == "int8_sym_tok":
            kq = quant_sym_per_token(kn, 8)
            vq = quant_sym_per_token(vn, 8)
        else:
            raise ValueError(scheme)
        out.append((torch.from_numpy(kq).unsqueeze(0), torch.from_numpy(vq).unsqueeze(0)))
    return tuple(out)


def build_prefill_with_h2o(model, ids):
    h2o_scores = {}
    sdpa = modeling_llama.ALL_ATTENTION_FUNCTIONS["sdpa"]
    T = ids.shape[-1]
    cold_end = max(SINK_TOKENS, T - RECENT_WARM)

    def hook(module, q, k, v, mask, scaling=0.125, **kwargs):
        if cold_end > SINK_TOKENS:
            ql = q[0, :, -64:, :].float().reshape(3, 3, -1, 64)
            kc = k[0, :, SINK_TOKENS:cold_end, :].float()
            sc = torch.matmul(ql, kc.transpose(-1, -2)) * scaling
            h2o_scores[int(module.layer_idx)] = torch.softmax(sc, dim=-1).sum(dim=2).cpu().numpy()
        return sdpa(module, q, k, v, mask, scaling=scaling, **kwargs)

    with patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": hook}):
        prefill = model.model(ids, use_cache=True)
    first_logits = model.lm_head(prefill.last_hidden_state[:, -1:])
    cached = prefill.past_key_values.to_legacy_cache()
    del prefill
    return cached, first_logits, h2o_scores


@torch.inference_mode()
def eval_4k_family(model, tokenizer, family, ppl_steps=64, gen_steps=16):
    ids = context_ids(tokenizer, PAST, family)
    prompt_sha256 = hashlib.sha256(ids.numpy().tobytes()).hexdigest()

    cached_4k, first_logits_4k, h2o_4k = build_prefill_with_h2o(model, ids)
    first_tok_4k = first_logits_4k.argmax(dim=-1)

    split = PAST - ppl_steps
    pre_ids = ids[:, :split]
    eval_ids = ids[:, split:]
    cached_ppl, first_logits_ppl, h2o_ppl = build_prefill_with_h2o(model, pre_ids)

    l0_oracle = {}
    fp16_logits = None
    ref_gen = None
    ref_ppl = None
    results = []

    for m in METHODS:
        t0 = time.time()
        l0_metrics = {}

        if m["kind"] == "dense":
            # Pre-quantize prefill cache ONCE (fast + strictly causal!)
            q_4k = quantize_legacy_cache_dense(cached_4k, m["scheme"])
            q_ppl = quantize_legacy_cache_dense(cached_ppl, m["scheme"])

            # Single-step L0 oracle check + 16-step greedy gen
            gcache = DynamicCache.from_legacy_cache(q_4k)
            tok = first_tok_4k
            gen_toks = [int(tok.item())]
            step1_logits = None
            sdpa = modeling_llama.ALL_ATTENTION_FUNCTIONS["sdpa"]

            for step_idx in range(gen_steps - 1):
                if step_idx == 0:
                    def l0_hook(module, q, k, v, mask, scaling=0.125, **kwargs):
                        q_np, k_np, v_np = operands(q, k, v)
                        if module.layer_idx == 0:
                            if "ref" not in l0_oracle:
                                # Compute exact FP64 oracle from unquantized FP16 cache
                                k_fp = cached_4k[0][0][0].cpu().numpy().astype(np.float16).astype(np.float32)
                                v_fp = cached_4k[0][1][0].cpu().numpy().astype(np.float16).astype(np.float32)
                                k_all = np.concatenate([k_fp, k_np[:, -1:, :]], axis=1)
                                v_all = np.concatenate([v_fp, v_np[:, -1:, :]], axis=1)
                                l0_oracle["ref"] = dense_reference(q_np, k_all, v_all, scaling)
                            scores = (q_np @ k_np.swapaxes(1, 2)) * scaling
                            out_np = (softmax_np(scores) @ v_np).reshape(-1, 64)
                            diff = out_np.astype(np.float64) - l0_oracle["ref"]
                            l0_metrics["max_abs_err"] = float(np.max(np.abs(diff)))
                            l0_metrics["rel_l2_err"] = float(np.linalg.norm(diff) / np.linalg.norm(l0_oracle["ref"]))
                            return torch.from_numpy(out_np).unsqueeze(0).unsqueeze(0), None
                        return sdpa(module, q, k, v, mask, scaling=scaling, **kwargs)
                    with patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": l0_hook}):
                        out = model(tok, use_cache=True, past_key_values=gcache)
                    step1_logits = out.logits[0, -1].cpu().numpy()
                else:
                    out = model(tok, use_cache=True, past_key_values=gcache)

                # Incrementally quantize newly appended token (or newly closed 64-token tile for causal KIVI-INT4)
                T_now = gcache.layers[0].keys.shape[-2]
                if m["scheme"] == "int8_sym_tok":
                    for lyr_c in gcache.layers:
                        kn = lyr_c.keys[0, :, -1:, :].cpu().numpy().astype(np.float16).astype(np.float32)
                        vn = lyr_c.values[0, :, -1:, :].cpu().numpy().astype(np.float16).astype(np.float32)
                        lyr_c.keys[0, :, -1:, :] = torch.from_numpy(quant_sym_per_token(kn, 8))
                        lyr_c.values[0, :, -1:, :] = torch.from_numpy(quant_sym_per_token(vn, 8))
                elif m["scheme"] == "kivi4_causal" and (T_now - SINK_TOKENS) % TILE_SIZE == 0:
                    # A 64-token tile just closed! Quantize that exact closed tile causally.
                    for lyr_c in gcache.layers:
                        blk_k = lyr_c.keys[0, :, -TILE_SIZE:, :].cpu().numpy().astype(np.float16).astype(np.float32)
                        blk_v = lyr_c.values[0, :, -TILE_SIZE:, :].cpu().numpy().astype(np.float16).astype(np.float32)
                        xmin = np.min(blk_k, axis=1, keepdims=True)
                        xmax = np.max(blk_k, axis=1, keepdims=True)
                        sc = np.maximum(((xmax - xmin) / 15.0).astype(np.float16).astype(np.float32), 1e-6)
                        zp = xmin.astype(np.float16).astype(np.float32)
                        kq = np.clip(np.rint((blk_k - zp) / sc), 0, 15) * sc + zp
                        vq = quant_asym_per_token(blk_v, 4, group_size=32)
                        lyr_c.keys[0, :, -TILE_SIZE:, :] = torch.from_numpy(kq)
                        lyr_c.values[0, :, -TILE_SIZE:, :] = torch.from_numpy(vq)
                tok = out.logits[:, -1:].argmax(dim=-1)
                gen_toks.append(int(tok.item()))

            # 64-step teacher-forced PPL
            pcache = DynamicCache.from_legacy_cache(q_ppl)
            lp0 = torch.log_softmax(first_logits_ppl[0, 0].double(), dim=-1)
            nll = -float(lp0[eval_ids[0, 0]].item())
            for t in range(ppl_steps - 1):
                cur = eval_ids[:, t:t + 1]
                st = model(cur, use_cache=True, past_key_values=pcache)
                T_now = pcache.layers[0].keys.shape[-2]
                if m["scheme"] == "int8_sym_tok":
                    for lyr_c in pcache.layers:
                        kn = lyr_c.keys[0, :, -1:, :].cpu().numpy().astype(np.float16).astype(np.float32)
                        vn = lyr_c.values[0, :, -1:, :].cpu().numpy().astype(np.float16).astype(np.float32)
                        lyr_c.keys[0, :, -1:, :] = torch.from_numpy(quant_sym_per_token(kn, 8))
                        lyr_c.values[0, :, -1:, :] = torch.from_numpy(quant_sym_per_token(vn, 8))
                elif m["scheme"] == "kivi4_causal" and (T_now - SINK_TOKENS) % TILE_SIZE == 0:
                    for lyr_c in pcache.layers:
                        blk_k = lyr_c.keys[0, :, -TILE_SIZE:, :].cpu().numpy().astype(np.float16).astype(np.float32)
                        blk_v = lyr_c.values[0, :, -TILE_SIZE:, :].cpu().numpy().astype(np.float16).astype(np.float32)
                        xmin = np.min(blk_k, axis=1, keepdims=True)
                        xmax = np.max(blk_k, axis=1, keepdims=True)
                        sc = np.maximum(((xmax - xmin) / 15.0).astype(np.float16).astype(np.float32), 1e-6)
                        zp = xmin.astype(np.float16).astype(np.float32)
                        kq = np.clip(np.rint((blk_k - zp) / sc), 0, 15) * sc + zp
                        vq = quant_asym_per_token(blk_v, 4, group_size=32)
                        lyr_c.keys[0, :, -TILE_SIZE:, :] = torch.from_numpy(kq)
                        lyr_c.values[0, :, -TILE_SIZE:, :] = torch.from_numpy(vq)
                lp = torch.log_softmax(st.logits[0, -1].double(), dim=-1)
                nll -= float(lp[eval_ids[0, t + 1]].item())
            ppl64 = math.exp(nll / ppl_steps)

        else:
            # Sparse FP16 decode
            def make_sparse_hook(h2o_map, record_l0=False):
                def hook(module, q, k, v, mask, scaling=0.125, dropout=0, **_):
                    lyr = int(module.layer_idx)
                    q_np, k_np, v_np = operands(q, k, v)
                    out_np = sparse_attention_decode(
                        q_np, k_np, v_np, scaling, m["mode"], m["budget"], h2o_map.get(lyr)
                    )
                    if record_l0 and lyr == 0:
                        ref = l0_oracle["ref"]
                        diff = out_np.astype(np.float64) - ref
                        l0_metrics["max_abs_err"] = float(np.max(np.abs(diff)))
                        l0_metrics["rel_l2_err"] = float(np.linalg.norm(diff) / np.linalg.norm(ref))
                    return torch.from_numpy(out_np).unsqueeze(0).unsqueeze(0), None
                return hook

            gcache = DynamicCache.from_legacy_cache(cached_4k)
            tok = first_tok_4k
            gen_toks = [int(tok.item())]
            step1_logits = None
            for step_idx in range(gen_steps - 1):
                with patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS",
                                  {"sdpa": make_sparse_hook(h2o_4k, record_l0=(step_idx == 0))}):
                    out = model(tok, use_cache=True, past_key_values=gcache)
                if step_idx == 0:
                    step1_logits = out.logits[0, -1].cpu().numpy()
                tok = out.logits[:, -1:].argmax(dim=-1)
                gen_toks.append(int(tok.item()))

            pcache = DynamicCache.from_legacy_cache(cached_ppl)
            lp0 = torch.log_softmax(first_logits_ppl[0, 0].double(), dim=-1)
            nll = -float(lp0[eval_ids[0, 0]].item())
            with patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS",
                              {"sdpa": make_sparse_hook(h2o_ppl, record_l0=False)}):
                for t in range(ppl_steps - 1):
                    cur = eval_ids[:, t:t + 1]
                    st = model(cur, use_cache=True, past_key_values=pcache)
                    lp = torch.log_softmax(st.logits[0, -1].double(), dim=-1)
                    nll -= float(lp[eval_ids[0, t + 1]].item())
            ppl64 = math.exp(nll / ppl_steps)

        if fp16_logits is None:
            fp16_logits = step1_logits
            ref_gen = gen_toks
            ref_ppl = ppl64
            top5_ref = list(np.argsort(fp16_logits)[-5:][::-1])
            top1_ref = int(top5_ref[0])

        top5 = list(np.argsort(step1_logits)[-5:][::-1])
        top1 = int(top5[0])
        drift = step1_logits - fp16_logits
        kl = kl_divergence(fp16_logits, step1_logits)
        gen_matches = sum(a == b for a, b in zip(gen_toks, ref_gen))
        prefix_match = 0
        for a, b in zip(gen_toks, ref_gen):
            if a == b:
                prefix_match += 1
            else:
                break

        rec = dict(
            id=m["id"], label=m["label"], kind=m["kind"], cold_bursts=m["cold_bursts"],
            layer0_max_abs_err=l0_metrics["max_abs_err"],
            layer0_rel_l2_err=l0_metrics["rel_l2_err"],
            logits_rel_l2_err=float(np.linalg.norm(drift) / np.linalg.norm(fp16_logits)),
            kl_divergence=kl,
            top1_match=bool(top1 == top1_ref),
            top5_overlap=len(set(top5) & set(top5_ref)),
            ppl64=round(ppl64, 5),
            delta_ppl64_pct=round(100.0 * (ppl64 - ref_ppl) / ref_ppl, 3),
            gen16_exact_matches=gen_matches,
            gen16_prefix_match=prefix_match,
            gen16_text=tokenizer.decode(gen_toks),
            elapsed_s=round(time.time() - t0, 2),
        )
        results.append(rec)
        print(
            f"[{family:10s}] {m['id']:22s} | L0_l2={rec['layer0_rel_l2_err']:.2e} | "
            f"KL={kl:.2e} top1={'OK' if rec['top1_match'] else 'NO'} top5={rec['top5_overlap']}/5 | "
            f"PPL64={ppl64:.4f} ({rec['delta_ppl64_pct']:+.2f}%) | gen={gen_matches:2d}/16 (pfx {prefix_match:2d}) | {rec['elapsed_s']:.1f}s",
            flush=True,
        )
    return dict(family=family, prompt_sha256=prompt_sha256, records=results)


def main():
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(
        CKPT, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(CKPT, local_files_only=True)

    prefix_check = verify_prefix_invariance(model, tokenizer)

    out = dict(
        model="HuggingFaceTB/SmolLM2-135M-Instruct",
        revision=REVISION,
        context_length=PAST,
        fp16_warm_tokens=WARM_TOTAL,
        fp16_cold_tokens=PAST - WARM_TOTAL,
        kivi4_causal_accounting=dict(
            sinks_fp16=4,
            residual_fp16=64,
            warm_quant_tokens=920,
            warm_total_tokens=988,
            cold_tokens=3108,
            cold_bursts_exact_no_meta_sharing=11090,
            note="Strictly causal KIVI-INT4 (B2) with 64-token FP16 residual buffer & exact K-tile metadata boundaries (M3)."
        ),
        prefix_invariance_check=prefix_check,
        families={},
    )
    for fam in ("operations", "inventory"):
        out["families"][fam] = eval_4k_family(model, tokenizer, fam)

    path = OUT_DIR / "accuracy_results.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
