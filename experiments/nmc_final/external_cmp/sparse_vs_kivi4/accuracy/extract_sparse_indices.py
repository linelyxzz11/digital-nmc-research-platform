"""Extract REAL SmolLM2-135M sparse attention token indices at 4K context for Ramulator replay."""
import hashlib
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama import modeling_llama

ROOT = Path(__file__).resolve().parents[3]
CKPT = Path("/tmp/smollm2-multilayer.KfKnRG")
OUT_DIR = ROOT / "external_cmp/sparse_vs_kivi4/accuracy"

sys.path.insert(0, str(ROOT / "baselines/kv_attention_sw"))
from benchmark import REVISION, context_ids, operands  # noqa: E402

PAST = 4096
WARM_TOTAL = 341          # 7.5 MiB SRAM @ 768 B/tok / 30 layers
SINK_TOKENS = 4           # [0..3] pinned in warm SRAM
RECENT_WARM = WARM_TOTAL - SINK_TOKENS  # 337 most recent [3759..4095] pinned in warm SRAM
COLD_START = SINK_TOKENS  # 4
COLD_END = PAST - RECENT_WARM  # 3759 -> 3,755 cold tokens [4..3758]
NUM_COLD = COLD_END - COLD_START  # 3755
PAGE_SIZE = 16
NUM_PAGES = (NUM_COLD + PAGE_SIZE - 1) // PAGE_SIZE  # 235
EXPORT_LAYERS = {0, 10, 20, 29}


def softmax_np(x):
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def quest_page_scores(q, k_cold):
    """
    q: (3, 3, 64), k_cold: (3, 3755, 64).
    Returns page upper-bound scores per (kv_head, q_sub, page): (3, 3, NUM_PAGES).
    """
    H_kv, N, D = k_cold.shape
    pad = NUM_PAGES * PAGE_SIZE - N
    if pad > 0:
        kp = np.pad(k_cold, ((0, 0), (0, pad), (0, 0)), mode="edge")
    else:
        kp = k_cold
    kp = kp.reshape(H_kv, NUM_PAGES, PAGE_SIZE, D)
    kmin = kp.min(axis=2)  # (3, P, 64)
    kmax = kp.max(axis=2)  # (3, P, 64)
    # q: (3, 3, 1, 64) * kmin/kmax: (3, 1, P, 64) -> max per dim, sum over D
    p1 = q[:, :, None, :] * kmin[:, None, :, :]
    p2 = q[:, :, None, :] * kmax[:, None, :, :]
    return np.maximum(p1, p2).sum(axis=-1) * 0.125  # (3, 3, P)


def pages_to_tokens(pages):
    toks = []
    for p in pages:
        s = COLD_START + int(p) * PAGE_SIZE
        e = min(COLD_END, s + PAGE_SIZE)
        toks.extend(range(s, e))
    return toks


@torch.inference_mode()
def extract_family(model, tokenizer, family):
    t0 = time.time()
    ids = context_ids(tokenizer, PAST, family)
    prompt_sha256 = hashlib.sha256(ids.numpy().tobytes()).hexdigest()

    # Prefill and capture H2O cumulative attention scores from the last 64 prefill tokens
    h2o_scores = {}  # layer -> (3, 3, NUM_COLD)
    sdpa = modeling_llama.ALL_ATTENTION_FUNCTIONS["sdpa"]

    def prefill_hook(module, q, k, v, mask, scaling=0.125, **kwargs):
        # Compute attention weights from last 64 query positions to cold keys [COLD_START:COLD_END]
        # q: (1, 9, T, 64), k: (1, 3, T, 64)
        ql = q[0, :, -64:, :].float().reshape(3, 3, 64, 64)
        kc = k[0, :, COLD_START:COLD_END, :].float()  # (3, 3755, 64)
        # scores: (3, 3, 64, 3755)
        sc = torch.matmul(ql, kc.transpose(-1, -2)) * scaling
        w = torch.softmax(sc, dim=-1).sum(dim=2)  # (3, 3, 3755)
        h2o_scores[int(module.layer_idx)] = w.cpu().numpy()
        return sdpa(module, q, k, v, mask, scaling=scaling, **kwargs)

    with patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": prefill_hook}):
        prefill = model.model(ids, use_cache=True)
    first_token = model.lm_head(prefill.last_hidden_state[:, -1:]).argmax(dim=-1)
    cached = prefill.past_key_values
    del prefill

    # Decode step 1: record exact decode attention weights for all 30 layers
    exported = {}
    stats_30L = {
        "gqa_kv_union_amp_878": [], "all_q_union_amp_878": [],
        "gqa_kv_union_amp_939": [], "all_q_union_amp_939": [],
        "shared_878_shard0_frac": [], "shared_939_shard0_frac": [],
        "h2o_878_shard0_frac": [],
    }

    def decode_hook(module, q, k, v, mask, scaling=0.125, **kwargs):
        lyr = int(module.layer_idx)
        q_np, k_np, v_np = operands(q, k, v)  # q:(3,3,64), k:(3,4097,64)
        scores = (q_np @ k_np.swapaxes(1, 2)) * scaling  # (3, 3, 4097)
        weights = softmax_np(scores)  # (3, 3, 4097)
        w_cold = weights[:, :, COLD_START:COLD_END]  # (3, 3, 3755)
        k_cold = k_np[:, COLD_START:COLD_END, :]
        q_pages = quest_page_scores(q_np, k_cold)  # (3, 3, 235)
        h2o_w = h2o_scores[lyr]  # (3, 3, 3755)

        # Compute 30-layer GQA union amplification stats
        for K, tag in ((878, "878"), (939, "939")):
            # Per-Q-head top-K
            per_kv_unions = []
            all_union = set()
            for kv_h in range(3):
                u = set()
                for q_s in range(3):
                    idx = np.argpartition(w_cold[kv_h, q_s], -K)[-K:]
                    u.update((idx + COLD_START).tolist())
                per_kv_unions.append(sorted(u))
                all_union.update(u)
            stats_30L[f"gqa_kv_union_amp_{tag}"].append(float(np.mean([len(u) for u in per_kv_unions]) / K))
            stats_30L[f"all_q_union_amp_{tag}"].append(float(len(all_union) / K))

            # Shared token-level top-K (max across all 9 Q heads)
            shared_sc = w_cold.max(axis=(0, 1))
            top_sh = np.argsort(shared_sc)[::-1][:K] + COLD_START
            stats_30L[f"shared_{tag}_shard0_frac"].append(float(np.mean(top_sh < 2048)))

            if tag == "878":
                h2o_sh = h2o_w.max(axis=(0, 1))
                top_h2o = np.argsort(h2o_sh)[::-1][:K] + COLD_START
                stats_30L["h2o_878_shard0_frac"].append(float(np.mean(top_h2o < 2048)))

        if lyr in EXPORT_LAYERS:
            lyr_rec = {}
            for K, tag in ((878, "k878"), (939, "k939")):
                # (a) Token-level Oracle Top-K (shared across all 9 Q heads)
                shared_sc = w_cold.max(axis=(0, 1))
                sh_score = (np.argsort(shared_sc)[::-1][:K] + COLD_START).tolist()
                sh_addr = sorted(sh_score)

                # (a2) Per-KV-head Oracle Top-K (3 separate lists of K tokens)
                per_kv = []
                kv_union = set()
                for kv_h in range(3):
                    sc_h = w_cold[kv_h].max(axis=0)
                    idx_h = (np.argsort(sc_h)[::-1][:K] + COLD_START).tolist()
                    per_kv.append(idx_h)
                    kv_union.update(idx_h)

                # (b) Per-Q-head Oracle Top-K union (realistic SpAtten/H2O GQA union)
                per_kv_q_union = []
                all_q_union = set()
                for kv_h in range(3):
                    u = set()
                    for q_s in range(3):
                        idx_q = np.argsort(w_cold[kv_h, q_s])[::-1][:K] + COLD_START
                        u.update(idx_q.tolist())
                    per_kv_q_union.append(sorted(u))
                    all_q_union.update(u)

                # (d) H2O heavy-hitter shared
                h2o_sh = h2o_w.max(axis=(0, 1))
                h2o_score = (np.argsort(h2o_sh)[::-1][:K] + COLD_START).tolist()
                h2o_addr = sorted(h2o_score)

                lyr_rec[tag] = dict(
                    K=K,
                    oracle_token_shared=dict(
                        score_order=sh_score,
                        addr_order=sh_addr,
                        shard0_count=sum(1 for t in sh_addr if t < 2048),
                        shard1_count=sum(1 for t in sh_addr if t >= 2048),
                    ),
                    oracle_per_kvhead=dict(
                        per_kv_score_order=per_kv,
                        token_union_addr_order=sorted(kv_union),
                        token_union_size=len(kv_union),
                        token_union_amp=round(len(kv_union) / K, 4),
                    ),
                    oracle_per_qhead_union=dict(
                        per_kv_head_union_addr_order=per_kv_q_union,
                        per_kv_head_union_sizes=[len(u) for u in per_kv_q_union],
                        gqa_kv_union_amp=round(float(np.mean([len(u) for u in per_kv_q_union]) / K), 4),
                        all_qhead_token_union_addr_order=sorted(all_q_union),
                        all_qhead_token_union_size=len(all_q_union),
                        all_qhead_token_union_amp=round(len(all_q_union) / K, 4),
                    ),
                    h2o_heavy_hitter_shared=dict(
                        score_order=h2o_score,
                        addr_order=h2o_addr,
                        shard0_count=sum(1 for t in h2o_addr if t < 2048),
                        shard1_count=sum(1 for t in h2o_addr if t >= 2048),
                    ),
                )

            # (c) Quest 16-token page-level Top-K
            q_page_sh = q_pages.max(axis=(0, 1))  # (235,)
            quest_rec = {}
            for P, ptag in ((55, "p55_880tok"), (59, "p59_944tok"), (40, "p40_640tok_metabudget")):
                pg_score = np.argsort(q_page_sh)[::-1][:P].tolist()
                pg_addr = sorted(pg_score)
                toks_addr = pages_to_tokens(pg_addr)
                toks_score = pages_to_tokens(pg_score)
                # Also per-Q-head Quest page union
                q_pg_union = set()
                for kv_h in range(3):
                    for q_s in range(3):
                        q_pg_union.update(np.argsort(q_pages[kv_h, q_s])[::-1][:P].tolist())
                quest_rec[ptag] = dict(
                    num_pages=P,
                    page_size=PAGE_SIZE,
                    pages_score_order=pg_score,
                    pages_addr_order=pg_addr,
                    token_indices_score_order=toks_score,
                    token_indices_addr_order=toks_addr,
                    num_tokens=len(toks_addr),
                    per_qhead_page_union_count=len(q_pg_union),
                    per_qhead_page_union_amp=round(len(q_pg_union) / P, 4),
                )
            lyr_rec["quest_page16"] = quest_rec
            exported[f"layer_{lyr}"] = lyr_rec

        return sdpa(module, q, k, v, mask, scaling=scaling, **kwargs)

    with patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": decode_hook}):
        model(first_token, past_key_values=cached, use_cache=True)

    summary_30L = {
        k: dict(mean=round(float(np.mean(v)), 4), min=round(float(np.min(v)), 4), max=round(float(np.max(v)), 4))
        for k, v in stats_30L.items()
    }
    print(
        f"[{family}] done in {time.time()-t0:.1f}s | "
        f"30L GQA KV-union amp @878: {summary_30L['gqa_kv_union_amp_878']['mean']:.3f}x "
        f"(all-9Q union: {summary_30L['all_q_union_amp_878']['mean']:.3f}x) | "
        f"shard0 frac @878: {summary_30L['shared_878_shard0_frac']['mean']:.3f}",
        flush=True,
    )
    return dict(
        family=family,
        prompt_sha256=prompt_sha256,
        first_token=int(first_token.item()),
        summary_30L=summary_30L,
        layers=exported,
    )


def main():
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(
        CKPT, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(CKPT, local_files_only=True)

    out = dict(
        model="HuggingFaceTB/SmolLM2-135M-Instruct",
        revision=REVISION,
        context_length=PAST,
        attention_tokens=PAST + 1,
        fp16_warm_tokens=WARM_TOTAL,
        fp16_warm_sinks=list(range(0, SINK_TOKENS)),
        fp16_warm_recent_range=[COLD_END, PAST - 1],
        fp16_cold_range=[COLD_START, COLD_END - 1],
        fp16_cold_tokens=NUM_COLD,
        kivi4_reference=dict(
            bytes_per_token=228,
            warm_tokens=1140,
            cold_tokens=2956,
            cold_bursts=10532,
            cold_bytes=10532 * 64,
        ),
        sparse_budgets=dict(
            k878_byte_matched=dict(tokens=878, bursts=878 * 12, bytes=878 * 768, pct_of_cold=round(100 * 878 / NUM_COLD, 2)),
            k939_strict_25pct=dict(tokens=939, bursts=939 * 12, bytes=939 * 768, pct_of_cold=round(100 * 939 / NUM_COLD, 2)),
            quest_page_meta_bursts=NUM_PAGES * 3 * 64 * 2 * 2 // 64,  # 2,820 bursts
        ),
        families={},
    )
    for fam in ("operations", "inventory"):
        out["families"][fam] = extract_family(model, tokenizer, fam)

    path = OUT_DIR / "real_sparse_indices.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {path} ({path.stat().st_size / 1024:.1f} KiB)", flush=True)


if __name__ == "__main__":
    main()
