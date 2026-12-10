"""Replay long-context SmolLM2 attention through two matched execution schedules."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.llama import modeling_llama

REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
SHARDS = 8
TILE_TOKENS = 256
CLOCK_MHZ = 500
TOTAL_MACS = 128
SHARED_LINK_BYTES_PER_CYCLE = 8
CACHE_BYTES = 15 * 2**19  # 7.5 MiB optional persistent KV, 0.5 MiB for scratch.


def context_ids(tokenizer, length, family):
    if family == "operations":
        intro = "Read this run log and identify the first station with an abnormal measurement.\n"
        entries = [
            f"Record {i}. Station S{i % 17:02}: pressure {105 + i % 7} kPa; "
            f"bearing {39 + i % 8} C. Operator {i % 5} logged normal operation.\n"
            for i in range(length // 5)
        ]
        suffix = "Station S14 alarm: pressure dropped to 68 kPa. Which station triggered the alarm?"
    else:
        intro = "Read the inventory log. Use the newest record when an item was moved.\n"
        entries = [
            f"Entry {i}. Part P{i % 23:02} was inspected at shelf {i % 19 + 1}. "
            f"Batch B{i // 9:03} was sealed with {8 + i % 17} replacements.\n"
            for i in range(length // 5)
        ]
        suffix = "Correction: part P04 was moved to shelf 27. Which shelf now stores P04?"
    prefix = tokenizer.encode(intro, add_special_tokens=False)
    ending = tokenizer.encode(suffix, add_special_tokens=False)
    room = length - 1 - len(prefix) - len(ending)
    assert room > 0
    body = tokenizer.encode("".join(entries), add_special_tokens=False, truncation=True, max_length=room)
    assert len(body) == room
    ids = [tokenizer.bos_token_id, *prefix, *body[:room], *ending]
    assert len(ids) == length
    return torch.tensor([ids], dtype=torch.long)


def operands(query, key, value):
    assert query.shape[0] == key.shape[0] == value.shape[0] == 1
    assert query.shape[-2] == 1 and key.shape == value.shape
    kv_heads, length, width = key.shape[1:]
    assert query.shape[1] % kv_heads == 0 and query.shape[-1] == width

    def fp16_storage(tensor):
        return tensor.detach().numpy().astype(np.float16).astype(np.float32)

    q = fp16_storage(query)[0, :, 0].reshape(kv_heads, -1, width)
    return q, fp16_storage(key)[0], fp16_storage(value)[0]


def stats(q, k, v, scale):
    scores = (q @ k.swapaxes(1, 2)) * scale
    peak = np.max(scores, axis=-1, keepdims=True)
    shifted = np.exp(scores - peak)
    return peak, shifted.sum(axis=-1, keepdims=True), shifted @ v


def merge(a, b):
    a_max, a_sum, a_num = a
    b_max, b_sum, b_num = b
    peak = np.maximum(a_max, b_max)
    left = np.exp(a_max - peak)
    right = np.exp(b_max - peak)
    return peak, left * a_sum + right * b_sum, left * a_num + right * b_num


def finish(acc):
    _peak, divisor, numer = acc
    return (numer / divisor).reshape(-1, numer.shape[-1])


def central(q, k, v, scale):
    acc = None
    for begin in range(0, k.shape[1], TILE_TOKENS):
        end = begin + TILE_TOKENS
        record = stats(q, k[:, begin:end], v[:, begin:end], scale)
        acc = record if acc is None else merge(acc, record)
    return finish(acc)


def bank_side(q, k, v, scale):
    bounds = np.linspace(0, k.shape[1], SHARDS + 1, dtype=int)
    partial = [stats(q, k[:, x:y], v[:, x:y], scale) for x, y in zip(bounds[:-1], bounds[1:])]
    while len(partial) > 1:
        partial = [merge(x, y) for x, y in zip(partial[::2], partial[1::2], strict=True)]
    return finish(partial[0])


def dense_reference(q, k, v, scale):
    return finish(stats(q.astype(np.float64), k.astype(np.float64), v.astype(np.float64), scale))


@torch.inference_mode()
def replay(model, ids):
    # Leave the long prefill on the model's native SDPA path, and avoid a
    # vocabulary projection for all positions.
    prefill = model.model(ids, use_cache=True)
    first = model.lm_head(prefill.last_hidden_state[:, -1:]).argmax(dim=-1)
    cached = prefill.past_key_values.to_legacy_cache()
    del prefill
    records = []
    traces = {}

    def attention(implementation, check):
        def run(module, q, k, v, mask, scaling, dropout=0, **_):
            assert not dropout and k.shape[-2] == ids.shape[-1] + 1
            if mask is not None:
                # Single-token causal decode should see every populated
                # context position, since these cases contain no padding.
                assert torch.all(mask if mask.dtype == torch.bool else mask == 0)
            q, k, v = operands(q, k, v)
            actual = implementation(q, k, v, scaling)
            if check:
                other = bank_side(q, k, v, scaling)
                ref = dense_reference(q, k, v, scaling)
                np.testing.assert_allclose(actual, ref, rtol=2e-4, atol=8e-6)
                np.testing.assert_allclose(other, ref, rtol=2e-4, atol=8e-6)
                records.append(dict(
                    layer=int(module.layer_idx), context_length=k.shape[1],
                    q_heads=q.shape[0] * q.shape[1], kv_heads=k.shape[0],
                    head_width=k.shape[2],
                    central_vs_reference_max_abs=float(np.max(np.abs(actual - ref))),
                    side_vs_reference_max_abs=float(np.max(np.abs(other - ref))),
                    central_vs_side_max_abs=float(np.max(np.abs(actual - other))),
                ))
            return torch.from_numpy(actual).unsqueeze(0).unsqueeze(0), None
        return run

    for name, fn in (("central", central), ("bank_side", bank_side)):
        cache = DynamicCache.from_legacy_cache(cached)
        with patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": attention(fn, name == "central")}):
            step = model(first, use_cache=True, past_key_values=cache)
        logits = step.logits[0, -1].cpu().numpy()
        traces[name] = logits
    assert len(records) == model.config.num_hidden_layers
    baseline, side = traces["central"], traces["bank_side"]
    drift = baseline - side
    second_logit, first_logit = np.sort(baseline)[-2:]
    return dict(
        prefill_tokens=int(ids.shape[-1]), attention_tokens=int(ids.shape[-1]) + 1,
        prompt_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
        first_token=int(first.item()), next_token_central=int(baseline.argmax()),
        next_token_bank_side=int(side.argmax()),
        logits_max_abs=float(np.max(np.abs(drift))),
        logits_relative_l2=float(np.linalg.norm(drift) / np.linalg.norm(baseline)),
        central_top1_margin=float(first_logit - second_logit),
        same_next_token=bool(baseline.argmax() == side.argmax()), layers=records,
    )


def ceildiv(a, b):
    return (a + b - 1) // b


@dataclass(frozen=True)
class Phases:
    cold_kv_bytes: int
    compute_mac_cycles: int
    dram_cycles: int
    link_bytes: int
    link_cycles: int
    optimistic_cycles: int


def model_architectures(length, layers, qheads, kvheads, width, cache_bytes, internal_GBps):
    # Identical memory-side bandwidth, cache allocation and MAC budget
    # on both sides. 1 GB/s = 2 B/cycle at the chosen 500 MHz clock.
    internal = internal_GBps * 2
    kv_token = 2 * kvheads * width * 2
    warm = min(length - 1, cache_bytes // (layers * kv_token))
    cold = (length - warm - 1) * kv_token
    appended = kv_token
    qbytes = 2 * qheads * width
    output = 4 * qheads * width
    summaries = SHARDS * qheads * (width + 2) * 4
    central_mac = ceildiv(2 * length * qheads * width, TOTAL_MACS)
    local_mac = ceildiv(2 * ceildiv(length, SHARDS) * qheads * width, TOTAL_MACS // SHARDS)
    dram = ceildiv(cold + appended, internal)
    link_central = cold + appended + qbytes + output
    link_side = appended + SHARDS * qbytes + summaries
    central_fixed = ceildiv(appended + qbytes + output, SHARED_LINK_BYTES_PER_CYCLE)
    shared_kv = ceildiv(cold, SHARED_LINK_BYTES_PER_CYCLE)
    required_side = ceildiv(link_side, SHARED_LINK_BYTES_PER_CYCLE)
    # Streaming baseline performs a single GQA-aware pass over cold K/V.
    # Both hide ideal linear MAC work under memory service. NMC still
    # reads the entire cold cache from its bank-facing DRAM interface.
    centralized = Phases(
        cold, central_mac, dram, link_central, ceildiv(link_central, SHARED_LINK_BYTES_PER_CYCLE),
        max(shared_kv, dram, central_mac) + central_fixed,
    )
    resident = Phases(
        cold, local_mac, dram, link_side, required_side,
        max(dram, local_mac) + required_side,
    )
    return dict(
        internal_dram_GBps=internal_GBps, shared_link_GBps=4, cache_budget_bytes=cache_bytes,
        warm_tokens_per_layer=warm, layers=layers, shards=SHARDS,
        centralized=asdict(centralized), bank_side=asdict(resident),
        link_traffic_reduction_pct=100 * (1 - link_side / link_central),
        ideal_speedup=centralized.optimistic_cycles / resident.optimistic_cycles,
        centralized_30layer_attention_only_ms=centralized.optimistic_cycles * layers / (CLOCK_MHZ * 1000),
        bank_side_30layer_attention_only_ms=resident.optimistic_cycles * layers / (CLOCK_MHZ * 1000),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--contexts", type=int, nargs="+", default=(1024, 2048, 4096))
    parser.add_argument("--families", nargs="+", default=("operations", "inventory"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True,
    ).eval()
    tok = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    data = dict(
        model="HuggingFaceTB/SmolLM2-135M-Instruct", revision=REVISION,
        memory_budget={"total_sram_mib": 8, "total_dram_mib": 256,
                       "attention_cache_mib": 7.5, "attention_scratch_mib": 0.5},
        precision="FP16 stored K/V and Q, FP32 attention and accumulation",
        control="Gemmini-style centralized tiled streaming attention, no forced NoC pass or KV replication",
        nmc="Eight memory-side shards and a stable pairwise softmax-statistics merge",
        timing_scope=("Optimistic attention-only timing model; no FPGA/RTL benchmark. "
                      "No exp/merge compute, refresh/bank conflicts, arbitration, or host scheduling costs. "
                      "The eight shards share the same aggregate bank-facing bandwidth as the control. "
                      "For bank-side execution only query, append, and partial statistics cross the shared host link."),
        results=[], timing=[],
    )
    cfg = model.config
    for length in args.contexts:
        if length + 1 > cfg.max_position_embeddings or length < SHARDS:
            parser.error(f"context {length} outside supported range")
        for family in args.families:
            observation = replay(model, context_ids(tok, length, family))
            data["results"].append(dict(family=family, **observation))
            print(length, family, observation["next_token_central"],
                  observation["logits_max_abs"], flush=True)
        head_width = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        timing = [model_architectures(
            length + 1, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads,
            head_width, cache, bw
        ) for cache in (0, CACHE_BYTES) for bw in (4, 8, 16)]
        data["timing"].append(dict(prefill_tokens=length, attention_tokens=length + 1, scenarios=timing))
        args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
