"""Prepare real SmolLM2-135M KIVI-INT4 (Ch64-K / g32-V + 4 FP16 sinks) hex fixtures + Ramulator deadlines."""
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

SW_DIR = Path(__file__).resolve().parents[2] / "baselines/kv_attention_sw"
sys.path.insert(0, str(SW_DIR))
from benchmark import REVISION, context_ids, dense_reference, operands  # noqa: E402

PAST = 4096
WARM = (570, 570)
BEATS_PER_TOK = 3
SINK_FP16 = 4
SHARED_INGRESS_CYCLES = 320  # (2*1152 + 4*64) / 8 = 320 cycles @ 500 MHz (4 GB/s)


def cycle_500mhz(dram_completion, offset_cycles):
    return offset_cycles + (dram_completion * 5 + 7) // 8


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


def quantize_kivi4(k, v):
    """
    k, v: (3, 4097, 64) float32 (from FP16).
    Tokens 0..3: FP16 sinks.
    Tokens 4..4096: K quantized per-channel asym INT4 over 64-token tiles (65 tiles);
                    V quantized per-token group-32 asym INT4.
    Returns packed nibbles, metadata, and dequantized FP32 reference tensors.
    """
    H, T, D = k.shape
    assert (H, T, D) == (3, 4097, 64)
    k_u4 = np.zeros((H, T, D), dtype=np.uint8)
    v_u4 = np.zeros((H, T, D), dtype=np.uint8)
    num_tiles = 65
    ktile_sc = np.zeros((num_tiles, H, D), dtype=np.float16)
    ktile_zp = np.zeros((num_tiles, H, D), dtype=np.float16)
    v_sc = np.zeros((T, H, 2), dtype=np.float16)
    v_zp = np.zeros((T, H, 2), dtype=np.float16)

    kq_f = k.copy()
    vq_f = v.copy()

    # K: per-channel asymmetric INT4 over 64-token tiles starting at token 4
    for tile_idx, start in enumerate(range(SINK_FP16, T, 64)):
        end = min(start + 64, T)
        blk = k[:, start:end, :]  # (3, L, 64)
        xmin = np.min(blk, axis=1, keepdims=True)
        xmax = np.max(blk, axis=1, keepdims=True)
        sc_f16 = np.maximum(((xmax - xmin) / 15.0).astype(np.float16), np.float16(1e-4))
        zp_f16 = xmin.astype(np.float16)
        sc_f32 = sc_f16.astype(np.float32)
        zp_f32 = zp_f16.astype(np.float32)
        q = np.clip(np.rint((blk - zp_f32) / sc_f32), 0, 15).astype(np.uint8)
        k_u4[:, start:end, :] = q
        ktile_sc[tile_idx] = sc_f16[:, 0, :]
        ktile_zp[tile_idx] = zp_f16[:, 0, :]
        kq_f[:, start:end, :] = q.astype(np.float32) * sc_f32 + zp_f32

    # V: per-token group-32 asymmetric INT4 for tokens 4..4096
    vs = v[:, SINK_FP16:, :].reshape(H, T - SINK_FP16, 2, 32)
    xmin = np.min(vs, axis=-1, keepdims=True)
    xmax = np.max(vs, axis=-1, keepdims=True)
    sc_f16 = np.maximum(((xmax - xmin) / 15.0).astype(np.float16), np.float16(1e-4))
    zp_f16 = xmin.astype(np.float16)
    sc_f32 = sc_f16.astype(np.float32)
    zp_f32 = zp_f16.astype(np.float32)
    qv = np.clip(np.rint((vs - zp_f32) / sc_f32), 0, 15).astype(np.uint8)
    v_u4[:, SINK_FP16:, :] = qv.reshape(H, T - SINK_FP16, D)
    v_sc[SINK_FP16:] = sc_f16[..., 0].transpose(1, 0, 2)  # (T-4, 3, 2)
    v_zp[SINK_FP16:] = zp_f16[..., 0].transpose(1, 0, 2)
    vq_f[:, SINK_FP16:, :] = (qv.astype(np.float32) * sc_f32 + zp_f32).reshape(H, T - SINK_FP16, D)

    return k_u4, v_u4, ktile_sc, ktile_zp, v_sc, v_zp, kq_f, vq_f


def load_timing(trace_path, callbacks_path, append_done_dram, prefetch_mode=False):
    by_addr = {}
    slots = [0, 0]
    for row in trace_path.read_text().splitlines():
        shard, bank, addr = map(int, row.split())
        by_addr[addr] = (shard, bank, slots[shard])
        slots[shard] += 1
    total_cold = sum(slots)

    offset = 0 if prefetch_mode else SHARED_INGRESS_CYCLES
    shard_times = [[0] * slots[0], [0] * slots[1]]
    arrivals = []
    with callbacks_path.open() as f:
        for rec in csv.DictReader(f):
            addr = int(rec["address"])
            shard, bank, idx = by_addr.pop(addr)
            assert shard == int(rec["shard"]) and bank == int(rec["bank"])
            at = cycle_500mhz(int(rec["done_cycle"]) + 1, offset)
            shard_times[shard][idx] = at
            arrivals.append(at)
    assert not by_addr and len(arrivals) == total_cold

    # Map bursts onto 3 data beats per cold token (every 64 cold tokens = 228 bursts: 36 meta + 192 data)
    deadlines = [np.zeros((2048 + s, BEATS_PER_TOK), dtype=np.int32) for s in (0, 1)]
    for s in (0, 1):
        cold_toks = 2048 - WARM[s]
        times = shard_times[s]
        for t in range(cold_toks):
            blk = t // 64
            in_blk = t % 64
            rem_toks = min(64, cold_toks - blk * 64)
            # 12 K-meta + ceil(rem_toks * 24 / 64) V-meta bursts (or remainder for last tile)
            base = blk * 228
            meta_bursts = min(36, len(times) - base - rem_toks * 3)
            meta_ready = max(times[base:base + meta_bursts]) if meta_bursts > 0 else 0
            data_base = base + meta_bursts + in_blk * 3
            for b in range(3):
                deadlines[s][WARM[s] + t, b] = max(meta_ready, times[data_base + b])

    append_500 = cycle_500mhz(append_done_dram, offset)
    shard_start = SHARED_INGRESS_CYCLES if prefetch_mode else append_500
    deadlines[1][-1, :] = append_500
    return deadlines, sorted(arrivals), shard_start, append_500, total_cold, slots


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
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--callbacks", type=Path, required=True)
    p.add_argument("--append-done-dram", type=int, required=True)
    p.add_argument("--prefetch-mode", action="store_true")
    p.add_argument("--family", choices=("operations", "inventory"), default="operations")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    qkv, token, digest = capture(args.checkpoint, args.family)
    q, k, v = qkv
    ref = dense_reference(q, k, v, 0.125)

    k_u4, v_u4, ktile_sc, ktile_zp, v_sc, v_zp, kq_f, vq_f = quantize_kivi4(k, v)
    quant_ref = dense_reference(q, kq_f, vq_f, 0.125)

    # Pack Q (FP16)
    hex_words_u16(args.out / "q.hex", q.astype(np.float16).view(np.uint16), 64)

    # Pack 4 FP16 sink tokens: shape (4, 6, 64) uint16 -> 4 lines of 384 uint16 = 6144 bits
    sinks_kv = np.concatenate((k[:, :4, :].transpose(1, 0, 2), v[:, :4, :].transpose(1, 0, 2)), axis=1)
    hex_words_u16(args.out / "sinks_fp16.hex", sinks_kv.astype(np.float16).view(np.uint16), 384)

    # Pack K/V nibbles: pair adjacent lanes (even=low nibble, odd=high nibble)
    # Shape: (4097, 6, 32) bytes = 192 bytes/token = 3 beats of 64 bytes
    kv_u4 = np.concatenate((k_u4.transpose(1, 0, 2), v_u4.transpose(1, 0, 2)), axis=1)  # (4097, 6, 64)
    kv_bytes = (kv_u4[:, :, 0::2] | (kv_u4[:, :, 1::2] << 4)).astype(np.uint8)  # (4097, 6, 32)
    assert kv_bytes.shape == (4097, 6, 32)

    # Pack V metadata: (4097, 12) uint16 -> [6 scales, 6 zps] = 192 bits/token
    vmeta = np.concatenate((v_sc.reshape(4097, 6), v_zp.reshape(4097, 6)), axis=1).view(np.uint16)

    for sid, sl in enumerate((slice(0, 2048), slice(2048, None))):
        hex_words_u8(args.out / f"kv{sid}.hex", kv_bytes[sl], 64)
        hex_words_u16(args.out / f"vmeta{sid}.hex", vmeta[sl], 12)
    hex_words_u8(args.out / "append.hex", kv_bytes[-1], 64)

    # Pack K tile metadata: (65, 3, 64) uint16 -> 65 lines of 192 uint16 = 3072 bits
    hex_words_u16(args.out / "ktile_sc.hex", ktile_sc.view(np.uint16), 192)
    hex_words_u16(args.out / "ktile_zp.hex", ktile_zp.view(np.uint16), 192)

    deadlines, arrivals, shard_start, append_500, total_cold, slots = load_timing(
        args.trace, args.callbacks, args.append_done_dram, prefetch_mode=args.prefetch_mode
    )
    for sid, times in enumerate(deadlines):
        np.savetxt(args.out / f"ready{sid}.hex", times.ravel(), fmt="%08x")
    np.savetxt(args.out / "arrivals.hex", arrivals, fmt="%08x")
    (args.out / "config.hex").write_text(
        f"{shard_start:08x}\n{append_500:08x}\n{total_cold:08x}\n{slots[0]:08x}\n{slots[1]:08x}\n"
    )
    np.save(args.out / "reference.npy", ref, allow_pickle=False)
    np.save(args.out / "quant_reference.npy", quant_ref, allow_pickle=False)
    print(f"Prepared {args.out}: family={args.family}, cold={total_cold} ({slots}), "
          f"start={shard_start}, append={append_500}, last_arr={max(arrivals)}", flush=True)


if __name__ == "__main__":
    main()
