"""End-to-end Codex M3 validation:
1. Exact byte-level SRAM budget proof (max_warm_quant = 918, NOT 920).
2. Token-addressed physical KIVI-INT4 witness at T=4096 (11,123 cold reads) + Codex sensitivity check.
3. Real Ramulator 2.1 DDR4-1600K multi-token replay across pos=4030..4105 (76 tokens spanning
   two complete tile closures: 4035->4036 Tile 62 and 4099->4100 Tile 63) for both Path A
   (SRAM-resident FP16 residual + tile-close flush) and Path B (DRAM-backed 12-beat FP16 append).
4. Exact 0.0 suffix-substitution logit invariance on pinned SmolLM2-135M using the EXACT same
   CausalPhysicalKIVI4Cache (packed INT4 + FP16 residual) across both sides of tile closures.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Dict, List, Tuple
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama import modeling_llama

from causal_kivi4_cache import (
    BURST_BYTES,
    FP16_KV_BYTES,
    FULL_TILE_PACKED_BYTES,
    H_KV,
    H_Q,
    HEAD_DIM,
    K_TILE_SIZE,
    LAYER_SRAM_BYTES,
    NUM_LAYERS,
    Q_BYTES,
    SINK_SLOTS,
    TILE_CLOSE_COMPUTE_CYCLES_500MHZ,
    TILE_CLOSE_COMPUTE_DRAM_CYCLES,
    CausalPhysicalKIVI4Cache,
    ceildiv,
    estimate_engine_latency_500mhz,
    prove_sram_budget,
    write_fp16_append_trace,
    write_tile_close_flush_trace,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "m3_causal_cache"
WORK_DIR = Path("/tmp/nmc_m3_cache")
REPLAY_BIN = WORK_DIR / "replay_m3"
DDR4_CONFIG = ROOT / "baselines/ddr4_config.json"
CKPT = Path("/tmp/smollm2-multilayer.KfKnRG")

sys.path.insert(0, str(ROOT / "baselines/kv_attention_sw"))
from benchmark import context_ids, dense_reference  # noqa: E402


def parse_stat(path: Path, name: str, required: bool = True) -> float:
    m = re.findall(rf"^\s+{name}: (\S+)\s*$", path.read_text(), flags=re.M)
    if not m:
        if required:
            raise RuntimeError(f"Missing stat {name} in {path}")
        return 0.0
    assert len(m) == 1, (name, m)
    return float(m[0])


def run_ramulator_m3(
    read_trace: Path,
    work_dir: Path,
    write_mode: str = "none",
    write_spec: str = "0",
    window: int = 8,
    issue_mode: str = "shared_pool",
    append_bank: int = 15,
) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    stats = work_dir / "dram_stats.yaml"
    res = subprocess.run(
        [
            str(REPLAY_BIN),
            str(DDR4_CONFIG),
            str(read_trace),
            "2",
            str(window),
            "none",
            str(stats),
            write_mode,
            issue_mode,
            str(write_spec),
            str(append_bank),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    status = json.loads(res.stdout.splitlines()[-1])
    hits = int(parse_stat(stats, "read_row_hits"))
    misses = int(parse_stat(stats, "read_row_misses"))
    conflicts = int(parse_stat(stats, "read_row_conflicts"))
    w_hits = int(parse_stat(stats, "write_row_hits", required=False))
    w_misses = int(parse_stat(stats, "write_row_misses", required=False))
    w_conflicts = int(parse_stat(stats, "write_row_conflicts", required=False))
    avg_lat = parse_stat(stats, "avg_read_latency")
    refreshes = int(parse_stat(stats, "num_maintenance_reqs_served"))
    total_reads = status["completed_reads"]
    assert hits + misses + conflicts == total_reads
    elapsed = status["elapsed_cycles"]
    clock_ns = status["clock_ns"]
    read_bytes = total_reads * BURST_BYTES
    write_bytes = status["completed_writes"] * BURST_BYTES
    return dict(
        completed_reads=total_reads,
        completed_writes=status["completed_writes"],
        read_bytes=read_bytes,
        write_bytes=write_bytes,
        elapsed_dram_cycles=elapsed,
        last_read_dram_cycles=status["last_read_cycle"],
        write_start_dram_cycles=status["write_start_cycle"],
        write_done_dram_cycles=status["write_done_cycle"],
        drain_us=round(elapsed * clock_ns / 1000.0, 3),
        read_drain_us=round(status["last_read_cycle"] * clock_ns / 1000.0, 3),
        effective_read_GBps=round(read_bytes / (elapsed * clock_ns), 3),
        read_row_hits=hits,
        read_row_misses=misses,
        read_row_conflicts=conflicts,
        row_hit_rate_pct=round(100.0 * hits / total_reads, 2),
        row_conflict_rate_pct=round(100.0 * conflicts / total_reads, 2),
        write_row_hits=w_hits,
        write_row_misses=w_misses,
        write_row_conflicts=w_conflicts,
        avg_read_latency_dram=round(avg_lat, 2),
        refreshes=refreshes,
        shard_last_dram=status["shard_last_cycles"],
        peak_outstanding=status["peak_outstanding"],
    )


def summarize_percentiles(vals: List[float]) -> dict:
    arr = np.array(vals, dtype=np.float64)
    return dict(
        count=len(vals),
        min=round(float(np.min(arr)), 3),
        mean=round(float(np.mean(arr)), 3),
        p50=round(float(np.percentile(arr, 50)), 3),
        p95=round(float(np.percentile(arr, 95)), 3),
        p99=round(float(np.percentile(arr, 99)), 3),
        max=round(float(np.max(arr)), 3),
    )


def run_multi_token_dram_replay(start_pos: int = 4030, end_pos: int = 4105) -> dict:
    """Advance CausalPhysicalKIVI4Cache from 0..end_pos and replay Ramulator 2.1 across start_pos..end_pos."""
    print(f"[DRAM] Building causal state machine across pos=0..{end_pos}...", flush=True)
    cache = CausalPhysicalKIVI4Cache(store_tensors=False)
    snapshots = []
    trace_info = {}
    witness_4096 = None

    traces_dir = WORK_DIR / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    # Cache read trace by (cold_s0, cold_s1) since identical cold states share identical read trace
    read_trace_cache: Dict[Tuple[int, int], Tuple[Path, dict]] = {}

    for pos in range(end_pos + 1):
        cache.append_token(pos)
        if pos >= start_pos:
            snap = cache.snapshot()
            snapshots.append(snap)
            key = (snap.cold_tokens_s0, snap.cold_tokens_s1)
            if key not in read_trace_cache:
                tpath = traces_dir / f"read_s0_{key[0]}_s1_{key[1]}.txt"
                mpath = (
                    OUT_DIR / "witness_pos4095_manifest.csv"
                    if pos == 4095
                    else None
                )
                # Write manifest for the 4096-cached-token witness
                tmeta = cache.write_token_addressed_read_trace(tpath, manifest_path=None)
                read_trace_cache[key] = (tpath, tmeta)
            trace_info[pos] = read_trace_cache[key]

            if pos == 4095:
                # 4,096 cached tokens (0..4095): verify Codex exact witness!
                assert snap.total_live_tokens == 4096
                assert snap.sink_tokens == 4
                assert snap.closed_tiles_count == 63
                assert snap.live_residual_tokens == 60
                assert snap.empty_residual_slots == 4
                assert snap.warm_quant_total == 918
                assert snap.warm_ktiles_total == 15
                assert snap.sram_used_bytes == 262_032
                assert snap.sram_slack_bytes == 112
                assert snap.cold_tokens_s0 == 1555 and snap.cold_tokens_s1 == 1559
                assert len(snap.cold_ktiles_s0) == 25 and len(snap.cold_ktiles_s1) == 26
                assert snap.cold_read_bursts_s0 == 5549 and snap.cold_read_bursts_s1 == 5574
                assert snap.cold_read_bursts_total == 11123
                witness_4096 = dict(
                    snapshot=dataclasses.asdict(snap),
                    trace_breakdown=read_trace_cache[key][1],
                )
        cache.close_tile_if_full()

    assert witness_4096 is not None

    # Verify Codex single-step sensitivity point (11,123 reads + 12-burst FP16 append overlap_at:615)
    tpath_4096 = trace_info[4095][0]
    codex_sens_dram = run_ramulator_m3(
        tpath_4096,
        WORK_DIR / "codex_sens_11123_fp16app",
        write_mode="overlap_at:615",
        write_spec="12",
        window=8,
        append_bank=15,
    )
    print(
        f"[DRAM] Codex 11,123-read + 12-burst FP16 append witness: "
        f"{codex_sens_dram['elapsed_dram_cycles']} cyc ({codex_sens_dram['drain_us']} us), "
        f"row_hit={codex_sens_dram['row_hit_rate_pct']}%",
        flush=True,
    )

    # Prepare write traces for tile closures and FP16 appends
    wdir_traces = WORK_DIR / "write_traces"
    wdir_traces.mkdir(parents=True, exist_ok=True)
    flush_traces_4bg = {}
    flush_traces_b15 = {}
    fp16_app_traces = {}
    for snap in snapshots:
        if snap.will_close_tile_after_step:
            tid = snap.closing_tile_id
            p4 = wdir_traces / f"flush_tile{tid}_4bg.txt"
            write_tile_close_flush_trace(p4, tid, striped_4bg=True)
            flush_traces_4bg[tid] = p4
            p15 = wdir_traces / f"flush_tile{tid}_b15.txt"
            write_tile_close_flush_trace(p15, tid, striped_4bg=False)
            flush_traces_b15[tid] = p15
        else:
            pa = wdir_traces / f"fp16_append_pos{snap.pos}.txt"
            write_fp16_append_trace(pa, snap.pos)
            fp16_app_traces[snap.pos] = pa

    # Causal DRAM trigger for 384-cyc @ 500 MHz ingress (768 ns / 1.25 ns = 614.4 -> 615 DRAM cyc)
    CAUSAL_TRIGGER = 615

    # Build replay jobs for all 76 tokens across all 4 path configurations
    # To avoid redundant identical Ramulator runs while still verifying EVERY distinct (read_trace, write_mode, write_spec),
    # we run every unique configuration through Ramulator 2.1 in parallel!
    path_configs = [
        ("path_a_serial_4bg", "SRAM-resident FP16 residual + serial 228-burst 4-BG tile-close flush"),
        ("path_a_serial_bank15", "SRAM-resident FP16 residual + serial 228-burst Bank-15 tile-close flush"),
        ("path_a_overlap_4bg", "SRAM-resident FP16 residual + overlapped 228-burst 4-BG tile-close flush"),
        ("path_b_dram_fp16_append", "DRAM-backed 12-beat FP16 append + serial 228-burst 4-BG tile-close flush"),
    ]

    unique_jobs = {}
    step_job_keys = {name: [] for name, _ in path_configs}

    for snap in snapshots:
        rpath = trace_info[snap.pos][0]
        is_close = snap.will_close_tile_after_step
        tid = snap.closing_tile_id

        for pname, _ in path_configs:
            if pname == "path_a_serial_4bg":
                if is_close:
                    wmode, wspec = f"serial_after:{TILE_CLOSE_COMPUTE_DRAM_CYCLES}", str(flush_traces_4bg[tid])
                else:
                    wmode, wspec = "none", "0"
            elif pname == "path_a_serial_bank15":
                if is_close:
                    wmode, wspec = f"serial_after:{TILE_CLOSE_COMPUTE_DRAM_CYCLES}", str(flush_traces_b15[tid])
                else:
                    wmode, wspec = "none", "0"
            elif pname == "path_a_overlap_4bg":
                if is_close:
                    wmode, wspec = f"overlap_at:{CAUSAL_TRIGGER}", str(flush_traces_4bg[tid])
                else:
                    wmode, wspec = "none", "0"
            elif pname == "path_b_dram_fp16_append":
                if is_close:
                    wmode, wspec = f"serial_after:{TILE_CLOSE_COMPUTE_DRAM_CYCLES}", str(flush_traces_4bg[tid])
                else:
                    wmode, wspec = f"overlap_at:{CAUSAL_TRIGGER}", str(fp16_app_traces[snap.pos])
            else:
                raise ValueError(pname)

            jkey = (str(rpath), wmode, wspec)
            if jkey not in unique_jobs:
                unique_jobs[jkey] = (rpath, wmode, wspec)
            step_job_keys[pname].append((snap, jkey))

    print(
        f"[DRAM] Executing {len(unique_jobs)} distinct Ramulator 2.1 DDR4-1600K replays "
        f"(covering {len(snapshots)} tokens x {len(path_configs)} paths)...",
        flush=True,
    )

    def _exec(item):
        idx, (jkey, (rpath, wmode, wspec)) = item
        return jkey, run_ramulator_m3(
            rpath, WORK_DIR / f"run_{idx:03d}", write_mode=wmode, write_spec=wspec, window=8
        )

    dram_cache = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        for jkey, res in ex.map(_exec, enumerate(unique_jobs.items())):
            dram_cache[jkey] = res
    print(f"[DRAM] Completed {len(unique_jobs)} Ramulator replays in {time.time() - t0:.2f}s", flush=True)

    # Assemble per-path summaries (p50, p95, p99, max, mean) and tile-close breakdowns
    paths_out = {}
    for pname, pdesc in path_configs:
        dram_drain_us = []
        dram_drain_cyc = []
        attn_us = []
        step_us = []
        tile_close_events = []
        normal_events_sample = []

        for snap, jkey in step_job_keys[pname]:
            dres = dram_cache[jkey]
            eng = estimate_engine_latency_500mhz(
                dres,
                snap,
                append_path=pname,
                tile_close_overlapped=(pname == "path_a_overlap_4bg"),
            )
            dram_drain_us.append(dres["drain_us"])
            dram_drain_cyc.append(dres["elapsed_dram_cycles"])
            attn_us.append(eng["attn_only_us_at_500mhz"])
            step_us.append(eng["total_step_us_at_500mhz"])

            rec = dict(
                pos=snap.pos,
                live_residual=snap.live_residual_tokens,
                closed_tiles=snap.closed_tiles_count,
                cold_bursts=snap.cold_read_bursts_total,
                write_bursts=dres["completed_writes"],
                dram_drain_cycles=dres["elapsed_dram_cycles"],
                dram_drain_us=dres["drain_us"],
                read_drain_us=dres["read_drain_us"],
                row_hit_rate_pct=dres["row_hit_rate_pct"],
                attn_only_us=eng["attn_only_us_at_500mhz"],
                total_step_us=eng["total_step_us_at_500mhz"],
                tile_close_extra_rtl_cycles=eng["tile_close_extra_rtl_cycles"],
            )
            if snap.will_close_tile_after_step:
                rec["closing_tile_id"] = snap.closing_tile_id
                tile_close_events.append(rec)
            elif snap.pos in (4034, 4036, 4095, 4096, 4098, 4100):
                normal_events_sample.append(rec)

        paths_out[pname] = dict(
            description=pdesc,
            dram_drain_us=summarize_percentiles(dram_drain_us),
            dram_drain_cycles=summarize_percentiles(dram_drain_cyc),
            engine_attn_only_us_500mhz=summarize_percentiles(attn_us),
            engine_total_step_us_500mhz=summarize_percentiles(step_us),
            tile_close_events=tile_close_events,
            boundary_normal_steps=normal_events_sample,
        )

    return dict(
        window_positions=[start_pos, end_pos],
        num_tokens=len(snapshots),
        tile_closures=[
            dict(pos=s.pos, next_pos=s.pos + 1, closing_tile_id=s.closing_tile_id)
            for s in snapshots
            if s.will_close_tile_after_step
        ],
        witness_4096_cached=witness_4096,
        codex_11123_fp16_append_replay=codex_sens_dram,
        paths=paths_out,
    )


def softmax_np(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


@torch.inference_mode()
def run_smollm2_step_by_step_with_physical_cache(
    model,
    token_ids: torch.Tensor,
    caches: Optional[List[CausalPhysicalKIVI4Cache]] = None,
    start_pos: int = 0,
    record_layer0_at: Optional[set] = None,
) -> Tuple[List[np.ndarray], List[CausalPhysicalKIVI4Cache], Dict[int, dict]]:
    """Run SmolLM2-135M token-by-token using 30 instances of CausalPhysicalKIVI4Cache(store_tensors=True)."""
    if caches is None:
        caches = [CausalPhysicalKIVI4Cache(store_tensors=True) for _ in range(NUM_LAYERS)]
    record_layer0_at = record_layer0_at or set()
    logits_list = []
    l0_records = {}

    for step_offset in range(token_ids.shape[1]):
        pos = start_pos + step_offset
        tok = token_ids[:, step_offset : step_offset + 1]
        pos_ids = torch.tensor([[pos]], dtype=torch.long)

        def physical_sdpa_hook(module, query, key, value, mask, scaling=0.125, **kwargs):
            lyr = int(module.layer_idx)
            c = caches[lyr]
            k_new = key[0].detach().float().cpu().numpy()  # (3, 1, 64)
            v_new = value[0].detach().float().cpu().numpy()  # (3, 1, 64)
            c.append_token(pos, k_new, v_new)

            k_all, v_all = c.get_attention_kv()  # (3, pos+1, 64)
            q_np = query[0].detach().float().cpu().numpy().reshape(H_KV, H_Q // H_KV, 1, HEAD_DIM)
            # (3, 3, 1, 64) @ (3, 1, 64, T) -> (3, 3, 1, T)
            scores = np.matmul(q_np, np.swapaxes(k_all[:, None, :, :], -1, -2)) * scaling
            w = softmax_np(scores)
            out = np.matmul(w, v_all[:, None, :, :]).reshape(1, H_Q, 1, HEAD_DIM)

            if lyr == 0 and pos in record_layer0_at:
                snap = c.snapshot()
                l0_records[pos] = dict(
                    pos=pos,
                    out=out[0, :, 0, :].copy(),
                    q=q_np.reshape(H_KV, 3, HEAD_DIM).copy(),
                    closed_tiles=snap.closed_tiles_count,
                    live_residual=snap.live_residual_tokens,
                    sram_used_bytes=snap.sram_used_bytes,
                    will_close=snap.will_close_tile_after_step,
                )

            # Seal 64-token FP16 residual buffer into packed 14,592 B INT4 tile AFTER attention
            c.close_tile_if_full()
            out_t = torch.from_numpy(out).transpose(1, 2).to(query.dtype)
            return out_t, None

        with patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": physical_sdpa_hook}):
            out = model(input_ids=tok, position_ids=pos_ids, use_cache=False)
        logits_list.append(out.logits[0, 0].detach().cpu().numpy().copy())

    return logits_list, caches, l0_records


@torch.inference_mode()
def run_causal_suffix_verification() -> dict:
    """Verify exact 0.0 suffix-substitution logit invariance on pinned SmolLM2-135M
    using the exact same CausalPhysicalKIVI4Cache (packed INT4 + FP16 residual)."""
    print("[Causal] Loading pinned SmolLM2-135M checkpoint...", flush=True)
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(
        CKPT, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(CKPT, local_files_only=True)

    # Test 1: Same-length 145-token suffix substitution across Tile 0 (67->68) and Tile 1 (131->132)
    seq_len = 145
    ids_orig = context_ids(tokenizer, seq_len, "operations")
    prompt_sha256 = hashlib.sha256(ids_orig.numpy().tobytes()).hexdigest()

    print(f"[Causal] Running baseline 145-token causal physical cache pass...", flush=True)
    t0 = time.time()
    base_logits, base_caches, _ = run_smollm2_step_by_step_with_physical_cache(model, ids_orig)
    print(f"[Causal] Baseline 145-token pass done in {time.time() - t0:.2f}s", flush=True)

    # Verify packed tile byte size on all 30 layers (2 closed tiles: 0 and 1)
    for lyr, c in enumerate(base_caches):
        assert len(c.closed_tiles) == 2
        for tile in c.closed_tiles:
            assert tile.packed_nbytes() == FULL_TILE_PACKED_BYTES

    test_positions = [37, 66, 67, 68, 70, 130, 131, 132]
    vocab_size = model.config.vocab_size
    suffix_results = []

    for cut_pos in test_positions:
        ids_mut = ids_orig.clone()
        # Deterministic different suffix strictly after cut_pos
        for j in range(cut_pos + 1, seq_len):
            ids_mut[0, j] = (int(ids_orig[0, j].item()) + 137 + j) % vocab_size
        mut_logits, _, _ = run_smollm2_step_by_step_with_physical_cache(model, ids_mut)
        prefix_deltas = [
            float(np.max(np.abs(base_logits[p] - mut_logits[p])))
            for p in range(cut_pos + 1)
        ]
        max_prefix_delta = max(prefix_deltas)
        at_cut_delta = prefix_deltas[cut_pos]
        next_pos_delta = float(np.max(np.abs(base_logits[cut_pos + 1] - mut_logits[cut_pos + 1])))
        assert max_prefix_delta == 0.0, f"Causal leak at cut_pos={cut_pos}: {max_prefix_delta}"
        suffix_results.append(dict(
            cut_pos=cut_pos,
            tile_state=(
                "tile_close_step" if (cut_pos >= 4 and (cut_pos - 4) % 64 == 63)
                else ("post_close_step" if (cut_pos >= 68 and (cut_pos - 4) % 64 == 0) else "open_tile")
            ),
            max_abs_logit_delta_over_prefix=max_prefix_delta,
            at_cut_pos_logit_delta=at_cut_delta,
            mutated_next_pos_logit_delta=round(next_pos_delta, 4),
            passed=(max_prefix_delta == 0.0),
        ))
        print(
            f"[Causal] cut_pos={cut_pos:3d} ({suffix_results[-1]['tile_state']:15s}): "
            f"max_prefix_delta={max_prefix_delta:.1f}, next_mut_delta={next_pos_delta:.4f}",
            flush=True,
        )

    # Test 2: 4K boundary check (pos=4035 -> 4036 Tile 62 close) using prefill 0..4029 + physical cache
    print("[Causal] Running 4K boundary verification across Tile 62 close (4035 -> 4036)...", flush=True)
    ids_4k = context_ids(tokenizer, 4040, "operations")
    prefill = model.model(ids_4k[:, :4030], use_cache=True)
    legacy_kv = prefill.past_key_values.to_legacy_cache()
    del prefill

    def init_4k_caches_from_prefill() -> List[CausalPhysicalKIVI4Cache]:
        cs = [CausalPhysicalKIVI4Cache(store_tensors=True) for _ in range(NUM_LAYERS)]
        for lyr in range(NUM_LAYERS):
            k_pre = legacy_kv[lyr][0][0].detach().float().cpu().numpy()  # (3, 4030, 64)
            v_pre = legacy_kv[lyr][1][0].detach().float().cpu().numpy()
            c = cs[lyr]
            # Fast bulk load preserving exact causal tile-by-tile sealing (0..4029 = 4 sinks + 62 closed tiles + 58 live residual)
            for p in range(SINK_SLOTS):
                c.append_token(p, k_pre[:, p : p + 1, :], v_pre[:, p : p + 1, :])
            for tid in range(62):
                s = SINK_SLOTS + tid * K_TILE_SIZE
                for p in range(s, s + K_TILE_SIZE):
                    c.append_token(p, k_pre[:, p : p + 1, :], v_pre[:, p : p + 1, :])
                c.close_tile_if_full()
            for p in range(SINK_SLOTS + 62 * K_TILE_SIZE, 4030):
                c.append_token(p, k_pre[:, p : p + 1, :], v_pre[:, p : p + 1, :])
            assert c.total_tokens == 4030 and len(c.closed_tiles) == 62 and len(c.live_residual_positions) == 58
        return cs

    caches_4k_a = init_4k_caches_from_prefill()
    logits_4k_a, caches_4k_a, l0_4k = run_smollm2_step_by_step_with_physical_cache(
        model, ids_4k[:, 4030:4040], caches=caches_4k_a, start_pos=4030, record_layer0_at={4035, 4036}
    )

    # Mutate tokens strictly after 4035 (i.e., 4036..4039) -> logits at 4030..4035 must have 0.0 delta!
    ids_4k_mut = ids_4k[:, 4030:4040].clone()
    for j in range(6, 10):  # corresponds to pos 4036..4039
        ids_4k_mut[0, j] = (int(ids_4k_mut[0, j].item()) + 251 + j) % vocab_size
    caches_4k_b = init_4k_caches_from_prefill()
    logits_4k_b, _, _ = run_smollm2_step_by_step_with_physical_cache(
        model, ids_4k_mut, caches=caches_4k_b, start_pos=4030
    )
    delta_4030_4035 = max(float(np.max(np.abs(logits_4k_a[i] - logits_4k_b[i]))) for i in range(6))
    delta_4036_mut = float(np.max(np.abs(logits_4k_a[6] - logits_4k_b[6])))
    assert delta_4030_4035 == 0.0, f"4K boundary causal leak: {delta_4030_4035}"

    # Verify Tile 62 sealed cleanly after pos 4035
    snap_4039 = caches_4k_a[0].snapshot()
    assert snap_4039.closed_tiles_count == 63
    assert caches_4k_a[0].closed_tiles[62].packed_nbytes() == FULL_TILE_PACKED_BYTES
    assert snap_4039.sram_used_bytes == 262_032

    print(
        f"[Causal] 4K Tile-62 boundary (4035->4036): max_prefix_delta(4030..4035)={delta_4030_4035:.1f}, "
        f"pos4036_mut_delta={delta_4036_mut:.4f}, tile62_bytes={caches_4k_a[0].closed_tiles[62].packed_nbytes()}",
        flush=True,
    )

    return dict(
        checkpoint=str(CKPT),
        prompt_family="operations",
        prompt_145_sha256=prompt_sha256,
        packed_tile_verified_bytes=FULL_TILE_PACKED_BYTES,
        suffix_substitution_145tok=suffix_results,
        all_145tok_exact_zero=all(r["max_abs_logit_delta_over_prefix"] == 0.0 for r in suffix_results),
        boundary_4k_tile62=dict(
            tested_positions=[4030, 4039],
            tile62_close_transition="4035->4036",
            pos4035_state=dict(
                closed_tiles=l0_4k[4035]["closed_tiles"],
                live_residual=l0_4k[4035]["live_residual"],
                sram_used_bytes=l0_4k[4035]["sram_used_bytes"],
                will_close=l0_4k[4035]["will_close"],
            ),
            pos4036_state=dict(
                closed_tiles=l0_4k[4036]["closed_tiles"],
                live_residual=l0_4k[4036]["live_residual"],
                sram_used_bytes=l0_4k[4036]["sram_used_bytes"],
                will_close=l0_4k[4036]["will_close"],
            ),
            max_abs_logit_delta_4030_to_4035=delta_4030_4035,
            mutated_pos4036_logit_delta=round(delta_4036_mut, 4),
            passed=(delta_4030_4035 == 0.0),
        ),
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    sram_proof = prove_sram_budget()
    print(
        f"[SRAM] Exact proof: layer={sram_proof['layer_sram_bytes']} B, "
        f"reserved_fp16={sram_proof['reserved_fp16_bytes']} B, "
        f"quant_budget={sram_proof['quant_warm_budget_bytes']} B -> "
        f"max_warm_quant={sram_proof['proven_max_warm_quant_tokens']} "
        f"(920 overflows by {-sram_proof['boundary_checks']['920']['slack_bytes']} B!)",
        flush=True,
    )

    dram_results = run_multi_token_dram_replay(start_pos=4030, end_pos=4105)
    causal_results = run_causal_suffix_verification()

    out = dict(
        sram_budget_proof=sram_proof,
        dram_multi_token_replay=dram_results,
        causal_smollm2_verification=causal_results,
    )
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[DONE] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
