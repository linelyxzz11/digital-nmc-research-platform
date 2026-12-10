"""Pack real FP16 KV and the matching completed DDR4 burst timeline."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama import modeling_llama

from benchmark import context_ids, dense_reference, operands, REVISION

PAST = 4096
BURSTS = 12
WARM = (170, 171)
SHARED_INGRESS_CYCLES = 384  # 2*1,152-byte Q plus 768-byte KV append, 8 B/cycle.


def cycle(dram_completion):
    return SHARED_INGRESS_CYCLES + (dram_completion * 5 + 7) // 8


def timing(trace, replies, meta):
    by_address = {}
    slots = [0, 0]
    for row in trace.read_text().splitlines():
        shard, bank, addr = map(int, row.split())
        by_address[addr] = shard, bank, slots[shard]
        slots[shard] += 1
    assert slots == [22536, 22524]
    deadlines = [np.zeros((2048 + s, BURSTS), dtype=np.int32) for s in (0, 1)]
    arrivals = []
    with replies.open() as remote:
        for rec in csv.DictReader(remote):
            address = int(rec["address"])
            shard, bank, index = by_address.pop(address)
            assert shard == int(rec["shard"]) and bank == int(rec["bank"])
            pos, burst = divmod(index, BURSTS)
            at = cycle(int(rec["done_cycle"]) + 1)
            deadlines[shard][pos + WARM[shard], burst] = at
            arrivals.append(at)
    assert not by_address and len(arrivals) == 45060
    status = json.loads(meta.read_text().splitlines()[-1])
    append = cycle(status["append_done_cycle"])
    assert 384 < append < min(arrivals)
    deadlines[1][-1, :] = append
    assert max(arrivals) == cycle(status["elapsed_cycles"])
    return deadlines, sorted(arrivals), status, append


def hex_words(path, bits, group):
    rows = np.asarray(bits, dtype=np.uint16).reshape(-1, group)
    with path.open("w") as dst:
        for row in rows:
            dst.write("".join(f"{int(value):04x}" for value in row[::-1]) + "\n")


@torch.inference_mode()
def capture(checkpoint, family):
    torch.set_num_threads(2)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    ids = context_ids(tokenizer, PAST, family)
    prefill = model.model(ids, use_cache=True)
    token = model.lm_head(prefill.last_hidden_state[:, -1:]).argmax(dim=-1)
    recorded = []
    sdpa = modeling_llama.ALL_ATTENTION_FUNCTIONS["sdpa"]

    def hook(module, q, k, v, mask, **kwargs):
        if module.layer_idx == 0:
            assert q.shape[-2] == 1 and k.shape[-2] == PAST + 1
            recorded.append(operands(q, k, v))
        return sdpa(module, q, k, v, mask, **kwargs)

    with patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": hook}):
        model(token, past_key_values=prefill.past_key_values, use_cache=True)
    assert len(recorded) == 1
    return recorded[0], int(token.item()), hashlib.sha256(ids.numpy().tobytes()).hexdigest()


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=True)
    qkv, token, digest = capture(args.checkpoint, args.family)
    q, k, v = qkv
    reference = dense_reference(q, k, v, 0.125)
    q_bits = q.astype(np.float16).view(np.uint16)
    kv = np.concatenate((k.transpose(1, 0, 2), v.transpose(1, 0, 2)), axis=1)
    assert kv.shape == (4097, 6, 64)
    kv_bits = kv.astype(np.float16).view(np.uint16)
    hex_words(args.out / "q.hex", q_bits, 64)
    for sid, sl in enumerate((slice(0, 2048), slice(2048, None))):
        hex_words(args.out / f"kv{sid}.hex", kv_bits[sl], 32)
    hex_words(args.out / "append.hex", kv_bits[-1], 32)
    deadlines, arrivals, status, append = timing(args.trace, args.replies, args.dram)
    for sid, times in enumerate(deadlines):
        np.savetxt(args.out / f"ready{sid}.hex", times.ravel(), fmt="%08x")
    np.savetxt(args.out / "arrivals.hex", arrivals, fmt="%08x")
    (args.out / "config.hex").write_text(f"{append:08x}\n")
    np.save(args.out / "reference.npy", reference, allow_pickle=False)
    (args.out / "workload.json").write_text(json.dumps(dict(
        model_revision=REVISION, family=args.family, prompt_sha256=digest, decode_token=token,
        attention_tokens=4097, q_heads=9, kv_heads=3, head_width=64, layer=0,
        cold_reads=len(arrivals), append_writes=12, append_done_cycle=append,
        last_cold_read_cycle=max(arrivals), dram=status, fixed_output_scale=2**24,
    ), indent=2) + "\n")
    print(args.family, token, float(np.max(np.abs(reference))), len(arrivals), append, max(arrivals), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "trace", "replies", "dram", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--family", choices=("operations", "inventory"), default="operations")
    prepare(p.parse_args())
