"""Real 30-layer SmolLM2-135M weight quantization accuracy benchmark (W8, symmetric/asymmetric W4, mixed)."""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CKPT = Path("/tmp/smollm2-multilayer.KfKnRG")
OUT_DIR = ROOT / "full_model/bank_side_linear"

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
        qmax = (1 << bits) - 1  # 15 for UINT4
        pad = (group_size - (cols % group_size)) % group_size
        wp = F.pad(w, (0, pad)) if pad else w
        wg = wp.view(rows, -1, group_size)
        wmin = wg.amin(dim=-1, keepdim=True)
        wmax = wg.amax(dim=-1, keepdim=True)
        scale = ((wmax - wmin).clamp(min=1e-8) / qmax).to(torch.float16).to(torch.float32)
        zp = wmin.to(torch.float16).to(torch.float32)
        q = torch.clamp(torch.round((wg - zp) / scale), 0, qmax)
        dq = (q * scale + zp).view(rows, -1)
        return dq[:, :cols] if pad else dq

def build_prompts(tok):
    ops_intro = "Read this run log and identify the first station with an abnormal measurement.\n"
    ops_entries = "".join(
        f"Record {i}. Station S{i % 17:02}: pressure {105 + i % 7} kPa; "
        f"bearing {39 + i % 8} C. Operator {i % 5} logged normal operation.\n"
        for i in range(40)
    )
    ops_suffix = "Station S14 alarm: pressure dropped to 68 kPa. Which station triggered the alarm?"

    inv_intro = "Read the inventory log. Use the newest record when an item was moved.\n"
    inv_entries = "".join(
        f"Entry {i}. Part P{i % 23:02} was inspected at shelf {i % 19 + 1}. "
        f"Batch B{i // 9:03} was sealed with {8 + i % 17} replacements.\n"
        for i in range(40)
    )
    inv_suffix = "Correction: part P04 was moved to shelf 27. Which shelf now stores P04?"

    chat_prompts = [
        "What is the capital of France?",
        "Explain why near-memory computing reduces data movement energy in LLM decoding.",
        "Translate the word water into Spanish.",
    ]
    samples = []
    for name, text in [("operations_log", ops_intro + ops_entries + ops_suffix),
                       ("inventory_log", inv_intro + inv_entries + inv_suffix)]:
        ids = tok.encode(text, return_tensors="pt")[:, :512]
        samples.append((name, ids))
    for i, cp in enumerate(chat_prompts):
        ids = tok.apply_chat_template([{"role": "user", "content": cp}], add_generation_prompt=True, tokenize=True, return_tensors="pt")
        samples.append((f"chat_{i}", ids))
    return samples

@torch.inference_mode()
def evaluate_model(model, samples, ref_outputs=None):
    per_sample = []
    total_nll = 0.0
    total_tokens = 0
    top1_matches = 0
    kls = []
    max_abs_diffs = []
    for idx, (name, ids) in enumerate(samples):
        out = model(ids)
        logits = out.logits[0]
        shift_logits = logits[:-1]
        shift_labels = ids[0, 1:]
        nll = F.cross_entropy(shift_logits, shift_labels, reduction="sum").item()
        total_nll += nll
        total_tokens += int(shift_labels.numel())
        last_logit = logits[-1]
        rec = {
            "name": name,
            "seq_len": int(ids.shape[1]),
            "nll": round(nll / int(shift_labels.numel()), 5),
            "ppl": round(math.exp(nll / int(shift_labels.numel())), 4),
            "top1_token": int(last_logit.argmax().item()),
        }
        if ref_outputs is not None:
            ref_last = ref_outputs[idx]["last_logit"]
            p_ref = F.softmax(ref_last, dim=-1)
            log_p_q = F.log_softmax(last_logit, dim=-1)
            log_p_ref = F.log_softmax(ref_last, dim=-1)
            kl = float(torch.sum(p_ref * (log_p_ref - log_p_q)).item())
            max_abs = float((last_logit - ref_last).abs().max().item())
            match = bool(rec["top1_token"] == ref_outputs[idx]["top1_token"])
            top1_matches += int(match)
            kls.append(kl)
            max_abs_diffs.append(max_abs)
            rec.update({
                "top1_match": match,
                "next_token_kl": round(kl, 6),
                "max_abs_logit_diff": round(max_abs, 4),
            })
        else:
            rec["last_logit"] = last_logit.clone()
        per_sample.append(rec)

    mean_nll = total_nll / total_tokens
    summary = {
        "mean_nll": round(mean_nll, 5),
        "perplexity": round(math.exp(mean_nll), 4),
        "total_eval_tokens": total_tokens,
    }
    if ref_outputs is not None:
        summary.update({
            "top1_match_rate": f"{top1_matches}/{len(samples)}",
            "top1_match_pct": round(100.0 * top1_matches / len(samples), 1),
            "mean_next_token_kl": round(float(np.mean(kls)), 6),
            "max_next_token_kl": round(float(np.max(kls)), 6),
            "mean_max_abs_logit_diff": round(float(np.mean(max_abs_diffs)), 4),
        })
    return summary, per_sample

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(CKPT, local_files_only=True)
    base_model = AutoModelForCausalLM.from_pretrained(CKPT, local_files_only=True, dtype=torch.float32).eval()
    samples = build_prompts(tok)

    orig_weights = {}
    for i, layer in enumerate(base_model.model.layers):
        for proj_name, mod in [
            ("q_proj", layer.self_attn.q_proj),
            ("k_proj", layer.self_attn.k_proj),
            ("v_proj", layer.self_attn.v_proj),
            ("o_proj", layer.self_attn.o_proj),
            ("gate_proj", layer.mlp.gate_proj),
            ("up_proj", layer.mlp.up_proj),
            ("down_proj", layer.mlp.down_proj),
        ]:
            orig_weights[(i, proj_name)] = mod.weight.data.clone()

    ref_summary, ref_samples = evaluate_model(base_model, samples)
    print(f"FP32 ref       : PPL={ref_summary['perplexity']:.4f} NLL={ref_summary['mean_nll']:.5f}")

    # (name, qkvo_cfg, ffn_cfg) where cfg = (bits, group_size, asymmetric)
    schemes = [
        ("w8_per_ch", (8, None, False), (8, None, False)),
        ("w4_sym_g32", (4, 32, False), (4, 32, False)),
        ("w4_sym_g64", (4, 64, False), (4, 64, False)),
        ("w4_sym_g128", (4, 128, False), (4, 128, False)),
        ("w4_asym_g64", (4, 64, True), (4, 64, True)),
        ("w4_asym_g32", (4, 32, True), (4, 32, True)),
        ("mixed_w8qkvo_w4asym64ffn", (8, None, False), (4, 64, True)),
        ("mixed_w8qkvo_w4sym64ffn", (8, None, False), (4, 64, False)),
    ]

    all_results = {
        "checkpoint": str(CKPT),
        "layers_quantized": 30,
        "fp32_reference": {
            "summary": ref_summary,
            "samples": [{k: v for k, v in s.items() if k != "last_logit"} for s in ref_samples],
        },
        "schemes": {},
    }

    for name, qkvo_cfg, ffn_cfg in schemes:
        for i, layer in enumerate(base_model.model.layers):
            for proj_name, mod in [
                ("q_proj", layer.self_attn.q_proj),
                ("k_proj", layer.self_attn.k_proj),
                ("v_proj", layer.self_attn.v_proj),
                ("o_proj", layer.self_attn.o_proj),
            ]:
                mod.weight.data.copy_(fake_quant_weight(orig_weights[(i, proj_name)], *qkvo_cfg))
            for proj_name, mod in [
                ("gate_proj", layer.mlp.gate_proj),
                ("up_proj", layer.mlp.up_proj),
                ("down_proj", layer.mlp.down_proj),
            ]:
                mod.weight.data.copy_(fake_quant_weight(orig_weights[(i, proj_name)], *ffn_cfg))
        summary, per_sample = evaluate_model(base_model, samples, ref_samples)
        summary["delta_ppl"] = round(summary["perplexity"] - ref_summary["perplexity"], 4)
        summary["delta_ppl_pct"] = round(100.0 * (summary["perplexity"] - ref_summary["perplexity"]) / ref_summary["perplexity"], 2)
        all_results["schemes"][name] = {"summary": summary, "samples": per_sample}
        print(
            f"{name:24s}: PPL={summary['perplexity']:.4f} (+{summary['delta_ppl_pct']:5.2f}%) | "
            f"top1={summary['top1_match_rate']} | mean_KL={summary['mean_next_token_kl']:.6f} | "
            f"max_KL={summary['max_next_token_kl']:.6f}"
        )

    out_path = OUT_DIR / "weight_quant_accuracy.json"
    out_path.write_text(json.dumps(all_results, indent=2) + "\n")
    print("Saved", out_path)

if __name__ == "__main__":
    main()
