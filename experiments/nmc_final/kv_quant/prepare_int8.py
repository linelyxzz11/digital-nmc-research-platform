"""Prepare real SmolLM2-135M INT8-quantized KV hex fixtures + Ramulator DDR4 deadlines for Verilator."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama import modeling_llama

SW_DIR = Path(__file__).resolve().parents[1] / "baselines/kv_attention_sw"
sys.path.insert(0, str(SW_DIR))
from benchmark import REVISION, context_ids, dense_reference, operands  # noqa: E402

PAST = 4096
WARM = (330, 331)
BEATS_PER_TOK = 6
SHARED_INGRESS_CYCLES = 344  # (2*1152 + 7*64) / 8 = 344 cycles @ 500 MHz (4 GB/s)


def cycle_500mhz(dram_completion):
    return SHARED_INGRESS_CYCLES + (dram_completion * 5 + 7) // 8


def quantize_int8_sym(x, po2=False):
    """Quantize (3, T, 64) float32 -> int8 (3, T, 64) and FP16 scale (3, T)."""
    amax = np.max(np.abs(x), axis=-1, keepdims=True)
    if po2:
        exp = np.ceil(np.log2(np.maximum(amax / 127.0, 1e-6)))
        scale_f16 = np.exp2(exp).astype(np.float16)
    else:
        scale_f16 = np.maximum(amax / 127.0, 1e-6).astype(np.float16)
    scale_f32 = np.maximum(scale_f16.astype(np.float32), 1e-6)
    q = np.clip(np.rint(x / scale_f32), -127, 127).astype(np.int8)
    return q, scale_f16[..., 0]  # (3, T, 64), (3, T)


def hex_words_u16(path, bits, group):
    rows = np.asarray(bits, dtype=np.uint16).reshape(-1, group)
    with path.open("w") as dst:
        for row in rows:
            dst.write("".join(f"{int(v):04x}" for v in row[::-1]) + "\n")


def hex_words_u8(path, bits, group):
    rows = np.asarray(bits, dtype=np.uint8).reshape(-1, group)
    with path.open("w") as dst:
        for row in rows:
            dst.write("".join(f"{int(v):02x}" for v in row[::-1]) + "\n")


def load_timing(trace_path, callbacks_path, append_done_dram, elapsed_dram):
    by_addr = {}
    slots = [0, 0]
    for row in trace_path.read_text().splitlines():
        shard, bank, addr = map(int, row.split())
        by_addr[addr] = (shard, bank, slots[shard])
        slots[shard] += 1
    assert slots == [10631, 10624], f"Unexpected shard burst counts: {slots}"

    # Per-shard burst completion cycles (at 500 MHz)
    shard_times = [[0] * slots[0], [0] * slots[1]]
    arrivals = []
    with callbacks_path.open() as f:
        for rec in csv.DictReader(f):
            addr = int(rec["address"])
            shard, bank, idx = by_addr.pop(addr)
            assert shard == int(rec["shard"]) and bank == int(rec["bank"])
            at = cycle_500mhz(int(rec["done_cycle"]) + 1)
            shard_times[shard][idx] = at
            arrivals.append(at)
    assert not by_addr and len(arrivals) == 21255

    # Map burst completion cycles onto 6 data beats per cold token.
    # Every 16 cold tokens = 99 bursts (3 scale bursts + 96 data bursts).
    # Each cold token's beat b becomes ready only after BOTH its data burst AND its block's scale bursts arrive!
    deadlines = [np.zeros((2048 + s, BEATS_PER_TOK), dtype=np.int32) for s in (0, 1)]
    for s in (0, 1):
        cold_toks = (2048 - WARM[s])
        times = shard_times[s]
        for t in range(cold_toks):
            blk = t // 16
            in_blk = t % 16
            rem_toks = min(16, cold_toks - blk * 16)
            scale_bursts = (rem_toks * 12 + 63) // 64
            base = blk * 99
            scale_ready = max(times[base:base + scale_bursts])
            data_base = base + scale_bursts + in_blk * 6
            for b in range(6):
                deadlines[s][WARM[s] + t, b] = max(scale_ready, times[data_base + b])

    append_500 = cycle_500mhz(append_done_dram)
    deadlines[1][-1, :] = append_500
    return deadlines, sorted(arrivals), append_500


@torch.inference_mode()
def capture(checkpoint, family):
    torch.set_num_threads(4)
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
            recorded.append(operands(q, k, v))
        return sdpa(module, q, k, v, mask, **kwargs)

    with patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": hook}):
        model(token, past_key_values=prefill.past_key_values, use_cache=True)
    return recorded[0], int(token.item()), hashlib.sha256(ids.numpy().tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=Path("/tmp/smollm2-multilayer.KfKnRG"))
    p.add_argument("--ramulator-dir", type=Path, required=True)
    p.add_argument("--ramulator-json", type=Path, required=True)
    p.add_argument("--config-name", type=str, default="int8_sym_tok_2s_w8")
    p.add_argument("--family", choices=("operations", "inventory"), default="operations")
    p.add_argument("--po2", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    qkv, token, digest = capture(args.checkpoint, args.family)
    q, k, v = qkv
    ref = dense_reference(q, k, v, 0.125)

    kq, sk = quantize_int8_sym(k, po2=args.po2)  # (3, 4097, 64), (3, 4097)
    vq, sv = quantize_int8_sym(v, po2=args.po2)

    # Software quantized reference for RTL bit-accuracy comparison
    kq_f = kq.astype(np.float32) * sk.astype(np.float32)[..., None]
    vq_f = vq.astype(np.float32) * sv.astype(np.float32)[..., None]
    quant_ref = dense_reference(q, kq_f, vq_f, 0.125)

    # Pack Q (FP16)
    q_bits = q.astype(np.float16).view(np.uint16)
    hex_words_u16(args.out / "q.hex", q_bits, 64)

    # Pack KV int8: shape (4097, 6, 64) -> 384 bytes per token = 6 beats of 64 bytes
    kv_i8 = np.concatenate((kq.transpose(1, 0, 2), vq.transpose(1, 0, 2)), axis=1).view(np.uint8)
    assert kv_i8.shape == (4097, 6, 64)
    # Pack scales: shape (4097, 6) uint16 -> 1 line of 96 bits per token
    scl_u16 = np.concatenate((sk.T, sv.T), axis=1).view(np.uint16)
    assert scl_u16.shape == (4097, 6)

    for sid, sl in enumerate((slice(0, 2048), slice(2048, None))):
        hex_words_u8(args.out / f"kv{sid}.hex", kv_i8[sl], 64)
        hex_words_u16(args.out / f"scl{sid}.hex", scl_u16[sl], 6)
    hex_words_u8(args.out / "append.hex", kv_i8[-1], 64)

    # Load Ramulator timing
    ram_list = json.loads(args.ramulator_json.read_text())
    ram_cfg = next(x for x in ram_list if x["name"] == args.config_name)
    deadlines, arrivals, append_500 = load_timing(
        args.ramulator_dir / "trace.txt",
        args.ramulator_dir / "callbacks.csv",
        ram_cfg["dram_append_done_cycles"],
        ram_cfg["dram_elapsed_cycles"],
    )
    for sid, times in enumerate(deadlines):
        np.savetxt(args.out / f"ready{sid}.hex", times.ravel(), fmt="%08x")
    np.savetxt(args.out / "arrivals.hex", arrivals, fmt="%08x")
    (args.out / "config.hex").write_text(f"{append_500:08x}\n")
    np.save(args.out / "reference.npy", ref, allow_pickle=False)
    np.save(args.out / "quant_reference.npy", quant_ref, allow_pickle=False)
    print(f"Prepared {args.out}: family={args.family}, append_500={append_500}, last_arr={max(arrivals)}", flush=True)


if __name__ == "__main__":
    main()
