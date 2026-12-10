"""Evaluate 5-prompt corpus PPL comparing strictly causal KIVI-INT4 vs 23.4%/25% Sparse baselines."""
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

ROOT = Path(__file__).resolve().parents[3]
CKPT = Path("/tmp/smollm2-multilayer.KfKnRG")
OUT_DIR = ROOT / "external_cmp/sparse_vs_kivi4/accuracy"

sys.path.insert(0, str(ROOT / "baselines/kv_attention_sw"))
from benchmark import REVISION, context_ids  # noqa: E402

sys.path.insert(0, str(OUT_DIR))
from eval_sparse_vs_kivi4 import (  # noqa: E402
    SINK_TOKENS,
    TILE_SIZE,
    causal_kivi4_sdpa_parallel,
    softmax_np,
)
sys.path.insert(0, str(ROOT / "kv_quant"))
from eval_kv_quant import quant_sym_per_token  # noqa: E402


def build_ppl_prompts(tok):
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


def make_int8_sdpa():
    sdpa = modeling_llama.ALL_ATTENTION_FUNCTIONS["sdpa"]
    def hook(module, query, key, value, mask, *args, **kwargs):
        k_np = key[0].detach().to(torch.float16).to(torch.float32).cpu().numpy()
        v_np = value[0].detach().to(torch.float16).to(torch.float32).cpu().numpy()
        kq = quant_sym_per_token(k_np, 8)
        vq = quant_sym_per_token(v_np, 8)
        return sdpa(module, query, torch.from_numpy(kq).unsqueeze(0).to(key.dtype),
                    torch.from_numpy(vq).unsqueeze(0).to(value.dtype), mask, *args, **kwargs)
    return hook


def make_causal_sparse_sdpa(mode, keep_frac, recent_window=32, page_size=16):
    """Causal per-position sparse attention for parallel PPL over prompts of length T."""
    def hook(module, query, key, value, mask, scaling=0.125, **kwargs):
        B, H_q, T, D = query.shape
        H_kv = key.shape[1]
        q_np = query[0].detach().float().cpu().numpy().reshape(H_kv, H_q // H_kv, T, D)
        k_fp = key[0].detach().to(torch.float16).to(torch.float32).cpu().numpy()
        v_fp = value[0].detach().to(torch.float16).to(torch.float32).cpu().numpy()
        sc = np.einsum("hgtd,hkd->hgtk", q_np, k_fp) * scaling
        t_idx = np.arange(T)[:, None]
        j_idx = np.arange(T)[None, :]
        causal = j_idx <= t_idx
        sc_causal = np.where(causal[None, None, :, :], sc, -1e9)
        w_full = softmax_np(sc_causal)  # (H_kv, G, T, T)

        keep_mask = causal.copy()  # (T, T) for shared, or per-head
        if mode in ("oracle_shared", "h2o_shared", "quest_shared"):
            # For each query pos t, keep sinks [0..3], recent [t-recent_window+1..t], and top-k of middle
            cum_w = np.cumsum(w_full.max(axis=(0, 1)), axis=0)  # (T, T): cumulative attn up to t
            for t in range(SINK_TOKENS + recent_window + 1, T):
                c_end = t - recent_window + 1
                n_cold = c_end - SINK_TOKENS
                k_keep = max(1, int(round(n_cold * keep_frac)))
                if k_keep >= n_cold:
                    continue
                keep_mask[t, SINK_TOKENS:c_end] = False
                if mode == "oracle_shared":
                    imp = w_full[:, :, t, SINK_TOKENS:c_end].max(axis=(0, 1))
                    top = np.argpartition(imp, -k_keep)[-k_keep:] + SINK_TOKENS
                    keep_mask[t, top] = True
                elif mode == "h2o_shared":
                    # Strictly causal H2O: cumulative attention from positions < t
                    imp = cum_w[t - 1, SINK_TOKENS:c_end]
                    top = np.argpartition(imp, -k_keep)[-k_keep:] + SINK_TOKENS
                    keep_mask[t, top] = True
                elif mode == "quest_shared":
                    num_p = (n_cold + page_size - 1) // page_size
                    P_keep = max(1, int(round(num_p * keep_frac)))
                    if P_keep >= num_p:
                        keep_mask[t, SINK_TOKENS:c_end] = True
                        continue
                    kc = k_fp[:, SINK_TOKENS:c_end, :]
                    pad = num_p * page_size - n_cold
                    kp = np.pad(kc, ((0, 0), (0, pad), (0, 0)), mode="edge") if pad > 0 else kc
                    kp = kp.reshape(H_kv, num_p, page_size, D)
                    kmin, kmax = kp.min(axis=2), kp.max(axis=2)
                    qt = q_np[:, :, t, :]  # (H_kv, G, D)
                    pg_sc = np.maximum(
                        qt[:, :, None, :] * kmin[:, None, :, :],
                        qt[:, :, None, :] * kmax[:, None, :, :]
                    ).sum(axis=-1).max(axis=(0, 1))
                    top_p = np.argpartition(pg_sc, -P_keep)[-P_keep:]
                    for p in top_p:
                        s = SINK_TOKENS + int(p) * page_size
                        e = min(c_end, s + page_size)
                        keep_mask[t, s:e] = True
            sc_m = np.where(keep_mask[None, None, :, :], sc, -1e9)
        else:
            raise ValueError(mode)
        w = softmax_np(sc_m)
        out = np.einsum("hgtk,hkd->hgtd", w, v_fp)
        return torch.from_numpy(out.reshape(1, H_q, T, D)).transpose(1, 2).to(query.dtype), None
    return hook


@torch.inference_mode()
def eval_corpus(model, samples, sdpa_fn):
    total_nll = 0.0
    total_tok = 0
    per_sample = {}
    with patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": sdpa_fn}):
        for name, ids in samples:
            logits = model(ids).logits[0, :-1].double()
            targets = ids[0, 1:]
            loss = F.cross_entropy(logits, targets, reduction="sum").item()
            n = int(targets.numel())
            total_nll += loss
            total_tok += n
            per_sample[name] = round(math.exp(loss / n), 4)
    return round(math.exp(total_nll / total_tok), 5), total_tok, per_sample


def main():
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(
        CKPT, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    ).eval()
    tok = AutoTokenizer.from_pretrained(CKPT, local_files_only=True)
    samples = build_ppl_prompts(tok)

    orig_sdpa = modeling_llama.ALL_ATTENTION_FUNCTIONS["sdpa"]
    def fp16_sdpa(module, query, key, value, mask, *args, **kwargs):
        k16 = key.to(torch.float16).to(key.dtype)
        v16 = value.to(torch.float16).to(value.dtype)
        return orig_sdpa(module, query, k16, v16, mask, *args, **kwargs)

    configs = [
        ("fp16_dense",             fp16_sdpa),
        ("int8_dense",             make_int8_sdpa()),
        ("kivi4_causal_dense",     causal_kivi4_sdpa_parallel),
        ("oracle_shared_23_4pct",  make_causal_sparse_sdpa("oracle_shared", 0.2338)),
        ("oracle_shared_25pct",    make_causal_sparse_sdpa("oracle_shared", 0.25)),
        ("quest_shared_23_4pct",   make_causal_sparse_sdpa("quest_shared", 0.2338)),
        ("quest_shared_17pct_meta",make_causal_sparse_sdpa("quest_shared", 0.1704)),
        ("h2o_shared_23_4pct",     make_causal_sparse_sdpa("h2o_shared", 0.2338)),
    ]
    results = []
    ref_ppl = None
    for name, fn in configs:
        t0 = time.time()
        ppl, ntok, per_s = eval_corpus(model, samples, fn)
        if ref_ppl is None:
            ref_ppl = ppl
        delta = round(100.0 * (ppl - ref_ppl) / ref_ppl, 3)
        rec = dict(id=name, ppl=ppl, delta_ppl_pct=delta, total_tokens=ntok, per_sample=per_s, elapsed_s=round(time.time() - t0, 2))
        results.append(rec)
        print(f"{name:24s} | PPL={ppl:.5f} ({delta:+.3f}%) | {per_s} | {rec['elapsed_s']:.1f}s", flush=True)

    out = dict(model="HuggingFaceTB/SmolLM2-135M-Instruct", revision=REVISION, corpus="5-prompt (ops_512, inv_512, 3 chat)", results=results)
    p = OUT_DIR / "ppl_5prompt_results.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {p}", flush=True)


if __name__ == "__main__":
    main()
