"""Evaluate multi-step perplexity (64 tokens) and 16-token greedy generation under KV quantization."""
import argparse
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

SW_DIR = Path(__file__).resolve().parents[1] / "baselines/kv_attention_sw"
sys.path.insert(0, str(SW_DIR))
from benchmark import REVISION, context_ids, operands  # noqa: E402

KV_DIR = Path(__file__).resolve().parents[1] / "kv_quant"
sys.path.insert(0, str(KV_DIR))
from eval_kv_quant import apply_scheme, compute_attention_fp32  # noqa: E402

CANDIDATES = [
    ("fp16", 0),
    ("int8_sym_tok", 0),
    ("int8_po2_tok", 0),
    ("int8_asym_tok", 0),
    ("k8sym_v4asym_g32", 0),
    ("k8sym_v4asym_g32", 4),
    ("k4asym_g32_v4asym_g32", 0),
    ("k4asym_g32_v4asym_g32", 4),
    ("k4asym_ch64_v4asym_g32", 4),
]


def quantize_legacy_cache(legacy_cache, scheme, sink_fp16):
    """Quantize a prefilled legacy KV cache in-place into float32 tensors representing dequantized values."""
    if scheme == "fp16":
        out = []
        for k, v in legacy_cache:
            out.append((k.to(torch.float16).to(torch.float32), v.to(torch.float16).to(torch.float32)))
        return tuple(out)
    out = []
    for k, v in legacy_cache:
        # k, v shape: (1, 3, T, 64)
        k_np = k[0].cpu().numpy().astype(np.float16).astype(np.float32)
        v_np = v[0].cpu().numpy().astype(np.float16).astype(np.float32)
        kq, vq = apply_scheme(k_np, v_np, scheme, sink_fp16=sink_fp16)
        out.append((torch.from_numpy(kq).unsqueeze(0), torch.from_numpy(vq).unsqueeze(0)))
    return tuple(out)


@torch.inference_mode()
def eval_ppl_and_gen(model, tokenizer, family, ppl_steps=64, gen_steps=16):
    ids = context_ids(tokenizer, 4096, family)
    # 1) Teacher-forced PPL on last ppl_steps tokens (prefill 4096 - ppl_steps)
    split = 4096 - ppl_steps
    pre_ids = ids[:, :split]
    eval_ids = ids[:, split:]  # shape (1, ppl_steps)
    prefill_ppl = model.model(pre_ids, use_cache=True)
    cached_ppl = prefill_ppl.past_key_values.to_legacy_cache()
    first_logits_ppl = model.lm_head(prefill_ppl.last_hidden_state[:, -1:])
    del prefill_ppl

    # 2) Full 4096 prefill for 16-token greedy generation
    prefill_gen = model.model(ids, use_cache=True)
    cached_gen = prefill_gen.past_key_values.to_legacy_cache()
    first_tok_gen = model.lm_head(prefill_gen.last_hidden_state[:, -1:]).argmax(dim=-1)
    del prefill_gen

    records = []
    ref_gen_tokens = None
    ref_ppl = None

    for scheme, sink in CANDIDATES:
        t0 = time.time()
        # --- PPL evaluation ---
        qcache = DynamicCache.from_legacy_cache(quantize_legacy_cache(cached_ppl, scheme, sink))
        # First target token is predicted from last prefill token (unquantized prefill)
        nll = 0.0
        # Predict eval_ids[0, 0] from first_logits_ppl
        lp0 = torch.log_softmax(first_logits_ppl[0, 0].double(), dim=-1)
        nll -= float(lp0[eval_ids[0, 0]].item())

        # Step through eval_ids[:, 0 .. ppl_steps-2] to predict eval_ids[:, 1 .. ppl_steps-1]
        for t in range(ppl_steps - 1):
            cur = eval_ids[:, t:t + 1]
            step = model(cur, use_cache=True, past_key_values=qcache)
            # Quantize the newly appended KV entry in-place for all layers
            if scheme != "fp16" and "ch64" not in scheme:
                for lyr_cache in qcache.layers:
                    kn = lyr_cache.keys[0, :, -1:, :].cpu().numpy().astype(np.float16).astype(np.float32)
                    vn = lyr_cache.values[0, :, -1:, :].cpu().numpy().astype(np.float16).astype(np.float32)
                    kq, vq = apply_scheme(kn, vn, scheme, sink_fp16=0)
                    lyr_cache.keys[0, :, -1:, :] = torch.from_numpy(kq)
                    lyr_cache.values[0, :, -1:, :] = torch.from_numpy(vq)
            lp = torch.log_softmax(step.logits[0, -1].double(), dim=-1)
            nll -= float(lp[eval_ids[0, t + 1]].item())
        ppl = math.exp(nll / ppl_steps)
        if ref_ppl is None:
            ref_ppl = ppl

        # --- 16-token greedy generation ---
        gcache = DynamicCache.from_legacy_cache(quantize_legacy_cache(cached_gen, scheme, sink))
        tok = first_tok_gen
        gen_toks = [int(tok.item())]
        for _ in range(gen_steps - 1):
            step = model(tok, use_cache=True, past_key_values=gcache)
            if scheme != "fp16" and "ch64" not in scheme:
                for lyr_cache in gcache.layers:
                    kn = lyr_cache.keys[0, :, -1:, :].cpu().numpy().astype(np.float16).astype(np.float32)
                    vn = lyr_cache.values[0, :, -1:, :].cpu().numpy().astype(np.float16).astype(np.float32)
                    kq, vq = apply_scheme(kn, vn, scheme, sink_fp16=0)
                    lyr_cache.keys[0, :, -1:, :] = torch.from_numpy(kq)
                    lyr_cache.values[0, :, -1:, :] = torch.from_numpy(vq)
            tok = step.logits[:, -1:].argmax(dim=-1)
            gen_toks.append(int(tok.item()))
        if ref_gen_tokens is None:
            ref_gen_tokens = gen_toks
        matches = sum(a == b for a, b in zip(gen_toks, ref_gen_tokens))
        prefix_match = 0
        for a, b in zip(gen_toks, ref_gen_tokens):
            if a == b:
                prefix_match += 1
            else:
                break
        text = tokenizer.decode(gen_toks)
        rec = dict(
            family=family, scheme=scheme, sink_fp16=sink,
            ppl_64=round(ppl, 6), delta_ppl_pct=round(100.0 * (ppl - ref_ppl) / ref_ppl, 4),
            gen_exact_matches=matches, gen_prefix_match=prefix_match, gen_steps=gen_steps,
            gen_text=text, elapsed_s=round(time.time() - t0, 2),
        )
        records.append(rec)
        print(
            f"[{family}] {scheme:24s} sink={sink} | PPL64={ppl:.4f} ({rec['delta_ppl_pct']:+.3f}%) | "
            f"gen={matches:2d}/{gen_steps} (prefix {prefix_match:2d}) | {text!r}",
            flush=True,
        )
    return records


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
    out = dict(model="HuggingFaceTB/SmolLM2-135M-Instruct", revision=REVISION, families={})
    for family in ("operations", "inventory"):
        out["families"][family] = eval_ppl_and_gen(model, tokenizer, family)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
