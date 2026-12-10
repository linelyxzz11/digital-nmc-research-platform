"""Real joint 30-layer SmolLM2-135M accuracy evaluation: Weight Quant x KV Quant."""
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama import modeling_llama

ROOT = Path(__file__).resolve().parents[2]
CKPT = Path("/tmp/smollm2-multilayer.KfKnRG")
OUT_DIR = ROOT / "full_model/joint_eval"

sys.path.insert(0, str(ROOT / "kv_quant"))
from eval_kv_quant import apply_scheme  # noqa: E402

sys.path.insert(0, str(ROOT / "baselines/kv_attention_sw"))
from benchmark import context_ids  # noqa: E402

def fake_quant_weight(w: torch.Tensor, bits: int, group_size: int | None, asymmetric: bool = False):
    rows, cols = w.shape
    if not asymmetric:
        qmax = (1 << (bits - 1)) - 1
        if group_size is None:
            amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
            scale = (amax / qmax).to(torch.float16).to(torch.float32)
            q = torch.clamp(torch.round(w / scale), -qmax, qmax)
            return q * scale
        pad = (group_size - (cols % group_size)) % group_size
        wp = F.pad(w, (0, pad)) if pad else w
        wg = wp.view(rows, -1, group_size)
        amax = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = (amax / qmax).to(torch.float16).to(torch.float32)
        q = torch.clamp(torch.round(wg / scale), -qmax, qmax)
        dq = (q * scale).view(rows, -1)
        return dq[:, :cols] if pad else dq
    else:
        qmax = (1 << bits) - 1
        pad = (group_size - (cols % group_size)) % group_size
        wp = F.pad(w, (0, pad)) if pad else w
        wg = wp.view(rows, -1, group_size)
        wmin = wg.amin(dim=-1, keepdim=True)
        wmax = wg.amax(dim=-1, keepdim=True)
        scale = ((wmax - wmin).clamp(min=1e-8) / qmax).to(torch.float16).to(torch.float32)
        zp = wmin.to(torch.float16).astype(torch.float32) if hasattr(wmin, "astype") else wmin.to(torch.float16).to(torch.float32)
        q = torch.clamp(torch.round((wg - zp) / scale), 0, qmax)
        dq = (q * scale + zp).view(rows, -1)
        return dq[:, :cols] if pad else dq

def make_quant_sdpa(kv_scheme: str, sink_fp16: int):
    orig_sdpa = modeling_llama.ALL_ATTENTION_FUNCTIONS["sdpa"]
    def quant_sdpa(module, query, key, value, attention_mask, *args, **kwargs):
        # Quantize K and V cache tensors in-place-equivalently (FP16 storage -> kv_scheme)
        # key, value shape: (B=1, H_kv=3, T, D=64)
        k_np = key[0].detach().to(torch.float16).to(torch.float32).cpu().numpy()
        v_np = value[0].detach().to(torch.float16).to(torch.float32).cpu().numpy()
        kq, vq = apply_scheme(k_np, v_np, kv_scheme, sink_fp16=sink_fp16)
        k_t = torch.from_numpy(kq).unsqueeze(0).to(key.dtype)
        v_t = torch.from_numpy(vq).unsqueeze(0).to(value.dtype)
        return orig_sdpa(module, query, k_t, v_t, attention_mask, *args, **kwargs)
    return quant_sdpa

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
        ids = tok.apply_chat_template([{"role": "user", "content": cp}], add_generation_prompt=True, tokenize=True, return_tensors="pt")
        samples.append((f"chat_{i}", ids))
    return samples

@torch.inference_mode()
def greedy_decode_16(model, ids, kv_scheme, sink_fp16):
    # Prefill builds cache, then 16 greedy decode steps with quantized KV attention
    with patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": make_quant_sdpa(kv_scheme, sink_fp16)}):
        out = model(ids, use_cache=True)
        cache = out.past_key_values
        first_logit = out.logits[0, -1].clone()
        tok_id = first_logit.argmax().reshape(1, 1)
        gen = [int(tok_id.item())]
        for _ in range(15):
            step = model(tok_id, past_key_values=cache, use_cache=True)
            cache = step.past_key_values
            tok_id = step.logits[0, -1].argmax().reshape(1, 1)
            gen.append(int(tok_id.item()))
    return gen, first_logit

@torch.inference_mode()
def eval_config(model, samples, kv_scheme, sink_fp16, ref=None):
    total_nll = 0.0
    total_tokens = 0
    kls = []
    top1_hits = 0
    per_sample = []

    with patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": make_quant_sdpa(kv_scheme, sink_fp16)}):
        for idx, (name, ids) in enumerate(samples):
            out = model(ids)
            logits = out.logits[0]
            shift_logits = logits[:-1]
            shift_labels = ids[0, 1:]
            nll = F.cross_entropy(shift_logits, shift_labels, reduction="sum").item()
            total_nll += nll
            total_tokens += int(shift_labels.numel())
            last_logit = logits[-1].clone()
            rec = {
                "name": name,
                "seq_len": int(ids.shape[1]),
                "ppl": round(math.exp(nll / int(shift_labels.numel())), 4),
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

    # 16-token greedy generation on operations_512 and inventory_512
    gen_res = {}
    for name, ids in samples[:2]:
        gen, _ = greedy_decode_16(model, ids, kv_scheme, sink_fp16)
        if ref is not None:
            ref_gen = ref["gen"][name]
            exact_matches = sum(int(a == b) for a, b in zip(gen, ref_gen))
            prefix = 0
            for a, b in zip(gen, ref_gen):
                if a == b:
                    prefix += 1
                else:
                    break
            gen_res[name] = {"tokens": gen, "match_of_16": exact_matches, "prefix_match": prefix}
        else:
            gen_res[name] = gen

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
            "top1_match_rate": f"{top1_hits}/{len(samples)}",
            "mean_next_token_kl": round(float(np.mean(kls)), 6),
            "ops_gen16_match": f"{gen_res['operations_512']['match_of_16']}/16",
            "ops_gen16_prefix": gen_res['operations_512']['prefix_match'],
            "inv_gen16_match": f"{gen_res['inventory_512']['match_of_16']}/16",
            "inv_gen16_prefix": gen_res['inventory_512']['prefix_match'],
        })
    return {"summary": summary, "samples": per_sample, "gen": gen_res}

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(CKPT, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(CKPT, local_files_only=True, dtype=torch.float32).eval()
    samples = build_ppl_prompts(tok)

    orig_weights = {}
    for i, layer in enumerate(model.model.layers):
        for pname, mod in [
            ("q_proj", layer.self_attn.q_proj), ("k_proj", layer.self_attn.k_proj),
            ("v_proj", layer.self_attn.v_proj), ("o_proj", layer.self_attn.o_proj),
            ("gate_proj", layer.mlp.gate_proj), ("up_proj", layer.mlp.up_proj),
            ("down_proj", layer.mlp.down_proj),
        ]:
            orig_weights[(i, pname)] = mod.weight.data.clone()

    def apply_w(w_cfg):
        for i, layer in enumerate(model.model.layers):
            for pname, mod in [
                ("q_proj", layer.self_attn.q_proj), ("k_proj", layer.self_attn.k_proj),
                ("v_proj", layer.self_attn.v_proj), ("o_proj", layer.self_attn.o_proj),
                ("gate_proj", layer.mlp.gate_proj), ("up_proj", layer.mlp.up_proj),
                ("down_proj", layer.mlp.down_proj),
            ]:
                if w_cfg is None:
                    mod.weight.data.copy_(orig_weights[(i, pname)])
                else:
                    mod.weight.data.copy_(fake_quant_weight(orig_weights[(i, pname)], *w_cfg))

    ref = eval_config(model, samples, "fp16", 0, ref=None)
    print(f"FP32+FP16_KV ref      : PPL={ref['summary']['perplexity']:.4f} | ops_gen={tok.decode(ref['gen']['operations_512'])!r} | inv_gen={tok.decode(ref['gen']['inventory_512'])!r}")

    configs = [
        ("w8_fp16_kv", (8, None, False), "fp16", 0),
        ("w8_int8_kv", (8, None, False), "int8_sym_tok", 0),
        ("w8_kivi_int4_kv", (8, None, False), "k4asym_ch64_v4asym_g32", 4),
        ("w4asym64_int8_kv", (4, 64, True), "int8_sym_tok", 0),
        ("w4asym64_mixed_k8v4_kv", (4, 64, True), "k8sym_v4asym_g32", 4),
        ("w4asym64_kivi_int4_kv", (4, 64, True), "k4asym_ch64_v4asym_g32", 4),
    ]

    results = {
        "checkpoint": str(CKPT),
        "fp32_fp16_kv_reference": {
            "summary": ref["summary"],
            "ops_gen_text": tok.decode(ref["gen"]["operations_512"]),
            "inv_gen_text": tok.decode(ref["gen"]["inventory_512"]),
        },
        "operating_points": {},
    }

    for name, w_cfg, kv_scheme, sink in configs:
        apply_w(w_cfg)
        res = eval_config(model, samples, kv_scheme, sink, ref=ref)
        s = res["summary"]
        results["operating_points"][name] = {
            "summary": s,
            "samples": res["samples"],
            "ops_gen_text": tok.decode(res["gen"]["operations_512"]["tokens"]),
            "inv_gen_text": tok.decode(res["gen"]["inventory_512"]["tokens"]),
        }
        print(
            f"{name:22s}: PPL={s['perplexity']:.4f} ({s['delta_ppl_pct']:+5.2f}%) | "
            f"top1={s['top1_match_rate']} | KL={s['mean_next_token_kl']:.5f} | "
            f"ops16={s['ops_gen16_match']} (pfx {s['ops_gen16_prefix']}) | "
            f"inv16={s['inv_gen16_match']} (pfx {s['inv_gen16_prefix']})"
        )

    out_path = OUT_DIR / "joint_accuracy.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print("Saved", out_path)

if __name__ == "__main__":
    main()
