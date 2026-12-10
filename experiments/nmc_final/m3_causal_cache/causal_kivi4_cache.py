"""Unified Causal Token-Addressed Physical KIVI-INT4 Cache State Machine (Codex M3).

Single source of truth for:
  1. Exact per-layer warm SRAM byte accounting (262,144 B = 7.5 MiB / 30 layers)
     with 4 FP16 sinks + 64-slot FP16 residual buffer + whole 768 B K-tile metadata
     records (proving max_warm_quant = 918, NOT 920).
  2. Dynamic causal token-by-token state transitions (never counting empty residual
     slots as live tokens) and explicit 14,592 B (228-burst) tile-close flushes.
  3. Token-addressed physical DDR4 read/write trace generation (K-tile metadata,
     per-token V metadata, per-token K/V nibbles, FP16 residual append, and
     tile-close flush).
  4. Exact packed INT4 + FP16-residual numerical storage and dequantization view
     for SmolLM2-135M causal suffix-substitution verification.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# --- SmolLM2-135M Architectural & NMC Physical Constants ---
NUM_LAYERS = 30
H_Q = 9
H_KV = 3
HEAD_DIM = 64

TOTAL_SRAM_BYTES = 15 * (2 ** 19)  # 7.5 MiB = 7,864,320 B
LAYER_SRAM_BYTES = TOTAL_SRAM_BYTES // NUM_LAYERS  # 262,144 B (256 KiB)

SINK_SLOTS = 4
RESIDUAL_SLOTS = 64
K_TILE_SIZE = 64

FP16_KV_BYTES = 2 * H_KV * HEAD_DIM * 2  # 768 B/token (12 x 64 B bursts)
RESERVED_FP16_BYTES = (SINK_SLOTS + RESIDUAL_SLOTS) * FP16_KV_BYTES  # 52,224 B
QUANT_WARM_BUDGET_BYTES = LAYER_SRAM_BYTES - RESERVED_FP16_BYTES  # 209,920 B

KV_NIBBLE_BYTES = H_KV * HEAD_DIM  # 96 B K + 96 B V = 192 B/token (3 bursts)
V_META_BYTES = H_KV * 2 * 2 * 2  # 3 KV heads x 2 groups x (scale,zp) x 2 B = 24 B/token
TOKEN_QUANT_BYTES = KV_NIBBLE_BYTES + V_META_BYTES  # 216 B/token
K_TILE_META_BYTES = H_KV * HEAD_DIM * 2 * 2  # 3 x 64 x 2 x 2 B = 768 B/tile (12 bursts)
FULL_TILE_PACKED_BYTES = K_TILE_SIZE * TOKEN_QUANT_BYTES + K_TILE_META_BYTES  # 14,592 B (228 bursts)

BURST_BYTES = 64
ROW_BYTES = 8192
ROWS_PER_BANK = 32768
Q_BYTES = H_Q * HEAD_DIM * 2  # 1,152 B

BANKS_SHARD0 = (0, 4, 8, 12)  # BG 0, 1, 2, 3
BANKS_SHARD1 = (9, 13, 1, 5)  # BG 2, 3, 0, 1 (phase-offset by 2 BGs)
FLUSH_BANK_SINGLE = 15        # Spare BG 3 bank
FLUSH_BANKS_4BG = (3, 7, 11, 15)  # Spare banks across all 4 bank groups

# 500 MHz on-chip tile-close reduction/quant/pack cycle budget (512-bit = 64 B/cyc SRAM bus):
#   Pass 1: read 64 x 768 B = 49,152 B FP16 residual for K per-channel & V group-32 min/max -> 768 cyc
#   Scale/reciprocal FP16 compute -> 16 cyc
#   Pass 2: read 49,152 B FP16 residual, quantize & pack to 14,592 B -> 768 cyc
TILE_CLOSE_COMPUTE_CYCLES_500MHZ = 768 + 16 + 768  # 1,552 cycles (3.104 us @ 500 MHz)
TILE_CLOSE_COMPUTE_DRAM_CYCLES = math.ceil(TILE_CLOSE_COMPUTE_CYCLES_500MHZ * 2.0 / 1.25)  # 2,484 DRAM cyc


def ceildiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def tile_id_for_pos(pos: int) -> int:
    assert pos >= SINK_SLOTS
    return (pos - SINK_SLOTS) // K_TILE_SIZE


def prove_sram_budget() -> dict:
    """Exact byte-level proof of per-layer warm SRAM occupancy and max warm quantized tokens."""
    assert TOTAL_SRAM_BYTES == 7_864_320
    assert LAYER_SRAM_BYTES == 262_144
    assert RESERVED_FP16_BYTES == 52_224
    assert QUANT_WARM_BUDGET_BYTES == 209_920
    assert FULL_TILE_PACKED_BYTES == 14_592
    assert FULL_TILE_PACKED_BYTES % BURST_BYTES == 0

    candidates = {}
    max_feasible = 0
    for w_q in range(890, 925):
        min_k_tiles = ceildiv(w_q, K_TILE_SIZE)
        used = w_q * TOKEN_QUANT_BYTES + min_k_tiles * K_TILE_META_BYTES
        slack = QUANT_WARM_BUDGET_BYTES - used
        fits = slack >= 0
        if fits:
            max_feasible = w_q
        if w_q in (896, 918, 919, 920):
            candidates[str(w_q)] = dict(
                warm_quant_tokens=w_q,
                min_k_tiles=min_k_tiles,
                token_data_and_vmeta_bytes=w_q * TOKEN_QUANT_BYTES,
                k_tile_meta_bytes=min_k_tiles * K_TILE_META_BYTES,
                quant_sram_bytes=used,
                total_layer_sram_bytes=RESERVED_FP16_BYTES + used,
                slack_bytes=slack,
                fits_budget=fits,
            )

    assert max_feasible == 918, f"Expected max_feasible=918, got {max_feasible}"
    whole_tiles = QUANT_WARM_BUDGET_BYTES // FULL_TILE_PACKED_BYTES
    assert whole_tiles == 14

    return dict(
        total_sram_bytes=TOTAL_SRAM_BYTES,
        num_layers=NUM_LAYERS,
        layer_sram_bytes=LAYER_SRAM_BYTES,
        sink_fp16_bytes=SINK_SLOTS * FP16_KV_BYTES,
        residual_fp16_bytes=RESIDUAL_SLOTS * FP16_KV_BYTES,
        reserved_fp16_bytes=RESERVED_FP16_BYTES,
        quant_warm_budget_bytes=QUANT_WARM_BUDGET_BYTES,
        token_quant_bytes=TOKEN_QUANT_BYTES,
        k_tile_meta_bytes=K_TILE_META_BYTES,
        full_tile_packed_bytes=FULL_TILE_PACKED_BYTES,
        full_tile_bursts=FULL_TILE_PACKED_BYTES // BURST_BYTES,
        amortized_naive_floor=QUANT_WARM_BUDGET_BYTES // 228,  # 920 (invalid!)
        proven_max_warm_quant_tokens=max_feasible,  # 918 (exact!)
        whole_tile_only_tiles=whole_tiles,
        whole_tile_only_tokens=whole_tiles * K_TILE_SIZE,  # 896
        whole_tile_only_slack_bytes=QUANT_WARM_BUDGET_BYTES - whole_tiles * FULL_TILE_PACKED_BYTES,
        boundary_checks=candidates,
    )


def pack_u4_nibbles(q_u8: np.ndarray) -> np.ndarray:
    """Pack uint8 values in [0, 15] of shape (H_kv, L, 64) into (H_kv, L, 32) uint8 bytes."""
    assert q_u8.dtype == np.uint8 and q_u8.shape[-1] == HEAD_DIM
    return (q_u8[..., 0::2] | (q_u8[..., 1::2] << 4)).astype(np.uint8)


def unpack_u4_nibbles(packed: np.ndarray) -> np.ndarray:
    """Unpack (H_kv, L, 32) uint8 bytes into (H_kv, L, 64) uint8 values in [0, 15]."""
    assert packed.dtype == np.uint8 and packed.shape[-1] == HEAD_DIM // 2
    out = np.empty(packed.shape[:-1] + (HEAD_DIM,), dtype=np.uint8)
    out[..., 0::2] = packed & 0x0F
    out[..., 1::2] = (packed >> 4) & 0x0F
    return out


@dataclass
class ClosedTileRecord:
    """Exact 14,592-byte packed KIVI-INT4 closed 64-token tile."""
    tile_id: int
    start_pos: int
    end_pos: int  # inclusive
    # Packed numerical payload (optional when running address/accounting-only replay)
    k_u4_packed: Optional[np.ndarray] = None  # (3, 64, 32) uint8 = 6,144 B
    v_u4_packed: Optional[np.ndarray] = None  # (3, 64, 32) uint8 = 6,144 B
    k_scale_f16: Optional[np.ndarray] = None  # (3, 1, 64) float16 = 384 B
    k_zp_f16: Optional[np.ndarray] = None     # (3, 1, 64) float16 = 384 B
    v_scale_f16: Optional[np.ndarray] = None  # (3, 64, 2) float16 = 768 B
    v_zp_f16: Optional[np.ndarray] = None     # (3, 64, 2) float16 = 768 B

    def packed_nbytes(self) -> int:
        if self.k_u4_packed is None:
            return FULL_TILE_PACKED_BYTES
        total = (
            self.k_u4_packed.nbytes
            + self.v_u4_packed.nbytes
            + self.k_scale_f16.nbytes
            + self.k_zp_f16.nbytes
            + self.v_scale_f16.nbytes
            + self.v_zp_f16.nbytes
        )
        assert total == FULL_TILE_PACKED_BYTES, f"Expected 14592 B, got {total}"
        return total

    def dequantize(self) -> Tuple[np.ndarray, np.ndarray]:
        assert self.k_u4_packed is not None
        kq_u8 = unpack_u4_nibbles(self.k_u4_packed).astype(np.float32)
        k_rec = kq_u8 * self.k_scale_f16.astype(np.float32) + self.k_zp_f16.astype(np.float32)

        vq_u8 = unpack_u4_nibbles(self.v_u4_packed).reshape(H_KV, K_TILE_SIZE, 2, 32).astype(np.float32)
        v_rec = (
            vq_u8 * self.v_scale_f16.astype(np.float32)[..., None]
            + self.v_zp_f16.astype(np.float32)[..., None]
        ).reshape(H_KV, K_TILE_SIZE, HEAD_DIM)
        return k_rec, v_rec


@dataclass
class StepSnapshot:
    """Exact physical state snapshot at query position `pos` (after appending token `pos`, before tile close)."""
    pos: int
    total_live_tokens: int
    sink_tokens: int
    live_residual_tokens: int
    empty_residual_slots: int
    closed_tiles_count: int
    closed_quant_tokens: int
    warm_quant_s0: int
    warm_quant_s1: int
    warm_quant_total: int
    warm_ktiles_s0: List[int]
    warm_ktiles_s1: List[int]
    warm_ktiles_total: int
    sram_used_bytes: int
    sram_slack_bytes: int
    cold_tokens_s0: int
    cold_tokens_s1: int
    cold_tokens_total: int
    cold_ktiles_s0: List[int]
    cold_ktiles_s1: List[int]
    cold_read_bursts_s0: int
    cold_read_bursts_s1: int
    cold_read_bursts_total: int
    will_close_tile_after_step: bool
    closing_tile_id: Optional[int]


class CausalPhysicalKIVI4Cache:
    """Single-layer Causal Token-Addressed Physical KIVI-INT4 Cache State Machine.

    Supports both:
      - Exact physical SRAM/DRAM accounting + token-addressed DDR4 trace generation.
      - Exact packed numerical storage (FP16 sinks + FP16 residual + packed INT4 closed tiles).
    """

    def __init__(
        self,
        shard_boundary: int = 2048,
        warm_s0_cap: int = 489,
        warm_s1_cap: int = 429,
        store_tensors: bool = False,
    ):
        assert warm_s0_cap + warm_s1_cap == 918
        self.shard_boundary = shard_boundary
        self.warm_s0_cap = warm_s0_cap
        self.warm_s1_cap = warm_s1_cap
        self.store_tensors = store_tensors

        self.total_tokens = 0
        self.sink_positions: List[int] = []
        self.live_residual_positions: List[int] = []
        self.closed_tiles: List[ClosedTileRecord] = []

        # Exact FP16 tensor storage (when store_tensors=True)
        self._sinks_k: List[np.ndarray] = []     # each (3, 1, 64) float16
        self._sinks_v: List[np.ndarray] = []
        self._res_k: List[np.ndarray] = []       # up to 64 entries, each (3, 1, 64) float16
        self._res_v: List[np.ndarray] = []
        # Cached dequantized closed tiles for fast attention evaluation (strictly derived from packed INT4)
        self._deq_closed_k: List[np.ndarray] = []
        self._deq_closed_v: List[np.ndarray] = []

    def append_token(
        self,
        pos: int,
        k_fp32: Optional[np.ndarray] = None,
        v_fp32: Optional[np.ndarray] = None,
    ) -> None:
        """Append token `pos` in FP16 to sinks (0..3) or the 64-slot FP16 residual buffer."""
        assert pos == self.total_tokens, f"Expected causal pos {self.total_tokens}, got {pos}"
        if pos < SINK_SLOTS:
            self.sink_positions.append(pos)
            if self.store_tensors:
                assert k_fp32 is not None and v_fp32 is not None
                self._sinks_k.append(k_fp32.astype(np.float16).reshape(H_KV, 1, HEAD_DIM))
                self._sinks_v.append(v_fp32.astype(np.float16).reshape(H_KV, 1, HEAD_DIM))
        else:
            assert len(self.live_residual_positions) < RESIDUAL_SLOTS, "Residual buffer overflow!"
            self.live_residual_positions.append(pos)
            if self.store_tensors:
                assert k_fp32 is not None and v_fp32 is not None
                self._res_k.append(k_fp32.astype(np.float16).reshape(H_KV, 1, HEAD_DIM))
                self._res_v.append(v_fp32.astype(np.float16).reshape(H_KV, 1, HEAD_DIM))
        self.total_tokens += 1

    def will_close_tile(self) -> bool:
        return len(self.live_residual_positions) == RESIDUAL_SLOTS

    def close_tile_if_full(self) -> Optional[ClosedTileRecord]:
        """Seal the 64-token FP16 residual buffer into a 14,592 B packed KIVI-INT4 tile AFTER attention."""
        if len(self.live_residual_positions) < RESIDUAL_SLOTS:
            return None
        start_pos = self.live_residual_positions[0]
        end_pos = self.live_residual_positions[-1]
        assert end_pos - start_pos + 1 == K_TILE_SIZE
        tid = tile_id_for_pos(start_pos)
        assert tid == len(self.closed_tiles)

        if self.store_tensors:
            k_blk = np.concatenate(self._res_k, axis=1).astype(np.float32)  # (3, 64, 64)
            v_blk = np.concatenate(self._res_v, axis=1).astype(np.float32)  # (3, 64, 64)

            # K: per-channel asymmetric INT4 over the closed 64-token tile
            k_min = np.min(k_blk, axis=1, keepdims=True)
            k_max = np.max(k_blk, axis=1, keepdims=True)
            k_sc_f16 = np.maximum(((k_max - k_min) / 15.0).astype(np.float16), np.float16(1e-4))
            k_zp_f16 = k_min.astype(np.float16)
            k_q = np.clip(
                np.rint((k_blk - k_zp_f16.astype(np.float32)) / k_sc_f16.astype(np.float32)),
                0, 15,
            ).astype(np.uint8)
            k_u4_packed = pack_u4_nibbles(k_q)

            # V: per-token group-32 asymmetric INT4
            v_grp = v_blk.reshape(H_KV, K_TILE_SIZE, 2, 32)
            v_min = np.min(v_grp, axis=-1, keepdims=True)
            v_max = np.max(v_grp, axis=-1, keepdims=True)
            v_sc_f16 = np.maximum(((v_max - v_min) / 15.0).astype(np.float16), np.float16(1e-4))
            v_zp_f16 = v_min.astype(np.float16)
            v_q = np.clip(
                np.rint((v_grp - v_zp_f16.astype(np.float32)) / v_sc_f16.astype(np.float32)),
                0, 15,
            ).astype(np.uint8).reshape(H_KV, K_TILE_SIZE, HEAD_DIM)
            v_u4_packed = pack_u4_nibbles(v_q)

            rec = ClosedTileRecord(
                tile_id=tid,
                start_pos=start_pos,
                end_pos=end_pos,
                k_u4_packed=k_u4_packed,
                v_u4_packed=v_u4_packed,
                k_scale_f16=k_sc_f16,
                k_zp_f16=k_zp_f16,
                v_scale_f16=v_sc_f16[..., 0],
                v_zp_f16=v_zp_f16[..., 0],
            )
            assert rec.packed_nbytes() == FULL_TILE_PACKED_BYTES
            dk, dv = rec.dequantize()
            self._deq_closed_k.append(dk)
            self._deq_closed_v.append(dv)
            self._res_k.clear()
            self._res_v.clear()
        else:
            rec = ClosedTileRecord(tile_id=tid, start_pos=start_pos, end_pos=end_pos)

        self.closed_tiles.append(rec)
        self.live_residual_positions.clear()
        return rec

    def get_attention_kv(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (k_f32, v_f32) of shape (3, total_tokens, 64) strictly from causal physical state."""
        assert self.store_tensors
        ks = []
        vs = []
        if self._sinks_k:
            ks.append(np.concatenate(self._sinks_k, axis=1).astype(np.float32))
            vs.append(np.concatenate(self._sinks_v, axis=1).astype(np.float32))
        if self._deq_closed_k:
            ks.extend(self._deq_closed_k)
            vs.extend(self._deq_closed_v)
        if self._res_k:
            ks.append(np.concatenate(self._res_k, axis=1).astype(np.float32))
            vs.append(np.concatenate(self._res_v, axis=1).astype(np.float32))
        k_all = np.concatenate(ks, axis=1)
        v_all = np.concatenate(vs, axis=1)
        assert k_all.shape == (H_KV, self.total_tokens, HEAD_DIM)
        return k_all, v_all

    def partition_closed_tokens(self) -> Tuple[List[int], List[int], List[int], List[int]]:
        """Partition all closed quantized positions into (warm_s0, warm_s1, cold_s0, cold_s1).

        Shard 0 owns closed positions in [4 .. shard_boundary - 1].
        Shard 1 owns closed positions in [shard_boundary .. closed_end].
        Most recent `warm_s0_cap` (489) on S0 and `warm_s1_cap` (429) on S1 stay in warm SRAM.
        """
        if not self.closed_tiles:
            return [], [], [], []
        closed_end = self.closed_tiles[-1].end_pos
        s0_all = list(range(SINK_SLOTS, min(self.shard_boundary, closed_end + 1)))
        s1_all = list(range(self.shard_boundary, closed_end + 1)) if closed_end >= self.shard_boundary else []

        warm_s0 = s0_all[-self.warm_s0_cap:] if len(s0_all) > self.warm_s0_cap else s0_all
        cold_s0 = s0_all[:-self.warm_s0_cap] if len(s0_all) > self.warm_s0_cap else []

        warm_s1 = s1_all[-self.warm_s1_cap:] if len(s1_all) > self.warm_s1_cap else s1_all
        cold_s1 = s1_all[:-self.warm_s1_cap] if len(s1_all) > self.warm_s1_cap else []

        return warm_s0, warm_s1, cold_s0, cold_s1

    def snapshot(self) -> StepSnapshot:
        """Compute and strictly verify exact SRAM occupancy, K-tile ownership, and cold burst counts."""
        pos = self.total_tokens - 1
        warm_s0, warm_s1, cold_s0, cold_s1 = self.partition_closed_tokens()

        warm_ktiles_s0 = sorted({tile_id_for_pos(p) for p in warm_s0})
        warm_ktiles_s1 = sorted({tile_id_for_pos(p) for p in warm_s1})
        # Under shared SRAM pool, distinct K-tiles held in SRAM (note S0/S1 warm ranges are disjoint here)
        warm_ktiles_union = sorted(set(warm_ktiles_s0) | set(warm_ktiles_s1))
        warm_quant_total = len(warm_s0) + len(warm_s1)

        sram_used = (
            RESERVED_FP16_BYTES
            + warm_quant_total * TOKEN_QUANT_BYTES
            + len(warm_ktiles_union) * K_TILE_META_BYTES
        )
        sram_slack = LAYER_SRAM_BYTES - sram_used
        assert sram_slack >= 0, (
            f"SRAM OVERFLOW at pos={pos}: used={sram_used} > {LAYER_SRAM_BYTES} "
            f"(warm_q={warm_quant_total}, warm_ktiles={len(warm_ktiles_union)})"
        )

        cold_ktiles_s0 = sorted({tile_id_for_pos(p) for p in cold_s0})
        cold_ktiles_s1 = sorted({tile_id_for_pos(p) for p in cold_s1})

        bursts_s0 = len(cold_ktiles_s0) * 12 + len(cold_s0) * 3 + ceildiv(len(cold_s0) * V_META_BYTES, BURST_BYTES)
        bursts_s1 = len(cold_ktiles_s1) * 12 + len(cold_s1) * 3 + ceildiv(len(cold_s1) * V_META_BYTES, BURST_BYTES)
        # Verify exact equivalence with ideal packed (216 B/tok + 12 bursts/K-tile)
        assert bursts_s0 == len(cold_ktiles_s0) * 12 + ceildiv(len(cold_s0) * TOKEN_QUANT_BYTES, BURST_BYTES)
        assert bursts_s1 == len(cold_ktiles_s1) * 12 + ceildiv(len(cold_s1) * TOKEN_QUANT_BYTES, BURST_BYTES)

        # Verify conservation of live tokens (empty residual slots NEVER counted as live!)
        live_res = len(self.live_residual_positions)
        empty_res = RESIDUAL_SLOTS - live_res
        closed_q = len(self.closed_tiles) * K_TILE_SIZE
        assert len(self.sink_positions) + warm_quant_total + len(cold_s0) + len(cold_s1) + live_res == self.total_tokens
        assert warm_quant_total + len(cold_s0) + len(cold_s1) == closed_q

        will_close = self.will_close_tile()
        closing_tid = tile_id_for_pos(self.live_residual_positions[0]) if will_close else None

        return StepSnapshot(
            pos=pos,
            total_live_tokens=self.total_tokens,
            sink_tokens=len(self.sink_positions),
            live_residual_tokens=live_res,
            empty_residual_slots=empty_res,
            closed_tiles_count=len(self.closed_tiles),
            closed_quant_tokens=closed_q,
            warm_quant_s0=len(warm_s0),
            warm_quant_s1=len(warm_s1),
            warm_quant_total=warm_quant_total,
            warm_ktiles_s0=warm_ktiles_s0,
            warm_ktiles_s1=warm_ktiles_s1,
            warm_ktiles_total=len(warm_ktiles_union),
            sram_used_bytes=sram_used,
            sram_slack_bytes=sram_slack,
            cold_tokens_s0=len(cold_s0),
            cold_tokens_s1=len(cold_s1),
            cold_tokens_total=len(cold_s0) + len(cold_s1),
            cold_ktiles_s0=cold_ktiles_s0,
            cold_ktiles_s1=cold_ktiles_s1,
            cold_read_bursts_s0=bursts_s0,
            cold_read_bursts_s1=bursts_s1,
            cold_read_bursts_total=bursts_s0 + bursts_s1,
            will_close_tile_after_step=will_close,
            closing_tile_id=closing_tid,
        )

    def write_token_addressed_read_trace(
        self,
        trace_path: Path,
        manifest_path: Optional[Path] = None,
    ) -> dict:
        """Emit an exact token-addressed physical DDR4 read trace from current live state.

        Every single 64 B burst is mapped deterministically to a physical (shard, bank, addr)
        and tagged with its exact record type:
          - K_META:  12 bursts per global K-tile ID touched by shard
          - V_META:  ceil(N_cold * 24 / 64) packed per-token V-metadata bursts
          - KV_DATA: 3 bursts per cold token (packed INT4 K+V nibbles)
        """
        _, _, cold_s0, cold_s1 = self.partition_closed_tokens()
        shard_cold = [cold_s0, cold_s1]
        shard_banks = [BANKS_SHARD0, BANKS_SHARD1]
        observed = set()
        counts = [0, 0]
        record_breakdown = []

        mf = manifest_path.open("w") if manifest_path is not None else None
        if mf is not None:
            mf.write("shard,bank,addr,kind,global_tile_id,token_start,token_end\n")

        with trace_path.open("w") as f:
            for s in (0, 1):
                cpos = shard_cold[s]
                ktiles = sorted({tile_id_for_pos(p) for p in cpos})
                assigned = shard_banks[s]
                # Staggered 8 KiB open-row cursors across the shard's 4 bank-group banks
                cursors = [slot * (ROW_BYTES // 4) for slot in range(4)]
                burst_idx = 0

                def emit_burst(kind: str, tid: int, t_start: int, t_end: int) -> None:
                    nonlocal burst_idx
                    slot = burst_idx % 4
                    bank = assigned[slot]
                    addr = bank * ROW_BYTES * ROWS_PER_BANK + cursors[slot]
                    cursors[slot] += BURST_BYTES
                    assert addr not in observed, f"Address collision: {addr}"
                    observed.add(addr)
                    f.write(f"{s} {bank} {addr}\n")
                    if mf is not None:
                        mf.write(f"{s},{bank},{addr},{kind},{tid},{t_start},{t_end}\n")
                    burst_idx += 1
                    counts[s] += 1

                # 1. Per-tile K metadata (12 bursts per global K-tile ID)
                k_meta_bursts = 0
                for tid in ktiles:
                    t0 = SINK_SLOTS + tid * K_TILE_SIZE
                    t1 = t0 + K_TILE_SIZE - 1
                    for _ in range(12):
                        emit_burst("K_META", tid, t0, t1)
                        k_meta_bursts += 1

                # 2. Per-token V metadata (packed 24 B/token -> ceil(N * 24 / 64) bursts)
                n_vmeta_bursts = ceildiv(len(cpos) * V_META_BYTES, BURST_BYTES)
                for vb in range(n_vmeta_bursts):
                    byte_lo = vb * BURST_BYTES
                    byte_hi = min(len(cpos) * V_META_BYTES - 1, (vb + 1) * BURST_BYTES - 1)
                    idx_lo = byte_lo // V_META_BYTES
                    idx_hi = byte_hi // V_META_BYTES
                    p_lo = cpos[idx_lo]
                    p_hi = cpos[idx_hi]
                    emit_burst("V_META", tile_id_for_pos(p_lo), p_lo, p_hi)

                # 3. Per-token K/V INT4 nibbles (3 bursts per live cold token)
                kv_bursts = 0
                for p in cpos:
                    tid = tile_id_for_pos(p)
                    for _ in range(3):
                        emit_burst("KV_DATA", tid, p, p)
                        kv_bursts += 1

                record_breakdown.append(dict(
                    shard=s,
                    cold_tokens=len(cpos),
                    cold_ktiles=len(ktiles),
                    ktile_id_range=[ktiles[0], ktiles[-1]] if ktiles else [],
                    k_meta_bursts=k_meta_bursts,
                    v_meta_bursts=n_vmeta_bursts,
                    kv_data_bursts=kv_bursts,
                    total_bursts=counts[s],
                ))

        if mf is not None:
            mf.close()

        return dict(
            shard_bursts=counts,
            total_bursts=sum(counts),
            unique_addresses=len(observed),
            shards=record_breakdown,
        )


def write_tile_close_flush_trace(trace_path: Path, tile_id: int, striped_4bg: bool = True) -> dict:
    """Write exact 228-burst (14,592 B) DDR4 write trace for a closing 64-token KIVI-INT4 tile."""
    n_bursts = FULL_TILE_PACKED_BYTES // BURST_BYTES  # 228
    base_row = 2048 + (tile_id % 16) * 4
    with trace_path.open("w") as f:
        if striped_4bg:
            # 57 bursts/bank (3,648 B < 8,192 B row) across spare banks (3, 7, 11, 15) -> 0 row conflicts
            cursors = [base_row * ROW_BYTES + slot * (ROW_BYTES // 4) for slot in range(4)]
            for i in range(n_bursts):
                slot = i % 4
                bank = FLUSH_BANKS_4BG[slot]
                addr = bank * ROW_BYTES * ROWS_PER_BANK + cursors[slot]
                cursors[slot] += BURST_BYTES
                f.write(f"{bank} {addr}\n")
        else:
            # Single spare bank 15 (128 bursts in row base_row + 100 bursts in row base_row+1)
            base_addr = (FLUSH_BANK_SINGLE * ROWS_PER_BANK + base_row) * ROW_BYTES
            for i in range(n_bursts):
                f.write(f"{FLUSH_BANK_SINGLE} {base_addr + i * BURST_BYTES}\n")
    return dict(
        tile_id=tile_id,
        write_bursts=n_bursts,
        write_bytes=FULL_TILE_PACKED_BYTES,
        striped_4bg=striped_4bg,
        banks=list(FLUSH_BANKS_4BG) if striped_4bg else [FLUSH_BANK_SINGLE],
    )


def write_fp16_append_trace(trace_path: Path, pos: int) -> dict:
    """Write exact 12-burst (768 B) DDR4 write trace for DRAM-backed FP16 residual append."""
    n_bursts = FP16_KV_BYTES // BURST_BYTES  # 12
    # Place in Bank 15, row 2048 + sequential token offset
    slot_in_res = (pos - SINK_SLOTS) % RESIDUAL_SLOTS if pos >= SINK_SLOTS else pos
    base_addr = (FLUSH_BANK_SINGLE * ROWS_PER_BANK + 2048) * ROW_BYTES + slot_in_res * FP16_KV_BYTES
    with trace_path.open("w") as f:
        for i in range(n_bursts):
            f.write(f"{FLUSH_BANK_SINGLE} {base_addr + i * BURST_BYTES}\n")
    return dict(pos=pos, write_bursts=n_bursts, write_bytes=FP16_KV_BYTES, bank=FLUSH_BANK_SINGLE)


def estimate_engine_latency_500mhz(
    dram_res: dict,
    snap: StepSnapshot,
    append_path: str,
    overlap_ingress: bool = True,
    root_cycles: int = 616,
    cycles_per_quant_token: int = 9,
    cycles_per_fp16_token: int = 12,
    tile_close_overlapped: bool = False,
) -> dict:
    """Estimate 500 MHz attention engine latency separately from DRAM drain.

    Models:
      - Host ingress: 2 * 1,152 B Q + 768 B FP16 K/V token = 3,072 B -> 384 RTL cycles @ 8 B/cyc.
      - Shard compute floor:
          * Shard 0: 4 FP16 sinks (12 cyc/tok) + warm_s0 + cold_s0 quantized tokens (9 cyc/tok)
          * Shard 1: live_residual FP16 tokens (12 cyc/tok) + warm_s1 + cold_s1 quantized tokens (9 cyc/tok)
      - Cold read completion & DRAM write/append completion converted from 800 MHz DDR4 (1.25 ns) to 500 MHz (2.0 ns).
      - Tile-close commit (when snap.will_close_tile_after_step is True):
          * On-chip reduction/quant/pack: 1,552 RTL cycles (3.104 us @ 500 MHz)
          * DDR4 228-burst (14,592 B) tile flush completion from Ramulator!
    """
    ingress_cyc = ceildiv(2 * Q_BYTES + FP16_KV_BYTES, 8)  # 384 cycles @ 500 MHz
    base = 0 if overlap_ingress else ingress_cyc
    last_cold_rtl = base + (dram_res["last_read_dram_cycles"] * 5 + 7) // 8
    write_done_rtl = base + (dram_res["write_done_dram_cycles"] * 5 + 7) // 8

    # Mixed FP16 (sinks + live residual) + INT4 (warm + cold) per-shard compute floor
    comp_s0 = snap.sink_tokens * cycles_per_fp16_token + (snap.warm_quant_s0 + snap.cold_tokens_s0) * cycles_per_quant_token
    comp_s1 = snap.live_residual_tokens * cycles_per_fp16_token + (snap.warm_quant_s1 + snap.cold_tokens_s1) * cycles_per_quant_token
    shard_compute_floor = ingress_cyc + max(comp_s0, comp_s1) + 20

    # Attention completion before any post-attention tile-close flush
    if append_path == "path_b_dram_fp16_append" and not snap.will_close_tile_after_step:
        # 12-beat FP16 append overlaps with reads
        shard_done_rtl = max(last_cold_rtl + 20, write_done_rtl + 20, shard_compute_floor)
        attn_total_rtl = shard_done_rtl + root_cycles
        tile_close_extra_rtl = 0
        step_total_rtl = attn_total_rtl
    elif snap.will_close_tile_after_step:
        shard_done_rtl = max(last_cold_rtl + 20, shard_compute_floor)
        attn_total_rtl = shard_done_rtl + root_cycles
        if tile_close_overlapped:
            # Tile-close compute runs in parallel with root merge (616 cyc) and overlaps DRAM write
            step_total_rtl = max(attn_total_rtl, shard_done_rtl + TILE_CLOSE_COMPUTE_CYCLES_500MHZ, write_done_rtl)
        else:
            # Strict serial post-attention tile-close: Ramulator already delayed write start by
            # TILE_CLOSE_COMPUTE_DRAM_CYCLES after last_read_dram_cycles!
            step_total_rtl = max(attn_total_rtl + TILE_CLOSE_COMPUTE_CYCLES_500MHZ, write_done_rtl)
        tile_close_extra_rtl = step_total_rtl - attn_total_rtl
    else:
        # Path A normal step (SRAM-resident FP16 residual write, 0 DRAM writes)
        shard_done_rtl = max(last_cold_rtl + 20, shard_compute_floor)
        attn_total_rtl = shard_done_rtl + root_cycles
        tile_close_extra_rtl = 0
        step_total_rtl = attn_total_rtl

    return dict(
        ingress_rtl_cycles=ingress_cyc,
        last_cold_rtl_cycle=last_cold_rtl,
        write_done_rtl_cycle=write_done_rtl,
        shard_compute_floor_cycles=shard_compute_floor,
        shard_done_rtl_cycle=shard_done_rtl,
        root_cycles=root_cycles,
        attn_only_rtl_cycles=attn_total_rtl,
        attn_only_us_at_500mhz=round(attn_total_rtl / 500.0, 3),
        tile_close_compute_rtl_cycles=TILE_CLOSE_COMPUTE_CYCLES_500MHZ if snap.will_close_tile_after_step else 0,
        tile_close_extra_rtl_cycles=tile_close_extra_rtl,
        total_step_rtl_cycles=step_total_rtl,
        total_step_us_at_500mhz=round(step_total_rtl / 500.0, 3),
    )
