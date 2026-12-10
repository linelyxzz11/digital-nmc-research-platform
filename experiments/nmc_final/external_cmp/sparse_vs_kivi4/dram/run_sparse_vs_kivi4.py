"""Run real SmolLM2-135M Sparse Top-K FP16 vs Dense KIVI-INT4 Ramulator 2.1 DDR4-1600K comparison."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from statistics import mean

from sparse_trace_lib import (
    BANKS_8_PHASE,
    BURST,
    FP16_COLD_TOTAL,
    FP16_WARM_TOTAL,
    ROW,
    ROWS_PER_BANK,
    ceildiv,
    estimate_attn_rtl_500mhz,
    run_ramulator,
    write_sparse_trace,
)

COLD_OFFSET = 4  # Global indices [4..3758] map to cold indices [0..3754]


def write_dense_kivi4_trace(trace_path, shard_bursts, stripe_bursts=1):
    with trace_path.open("w") as f:
        for s, nb in enumerate(shard_bursts):
            assigned = BANKS_8_PHASE[s]
            cursors = [slot * (ROW // 4) for slot in range(4)]
            for i in range(nb):
                slot = (i // stripe_bursts) % 4
                bank = assigned[slot]
                addr = bank * ROW * ROWS_PER_BANK + cursors[slot]
                cursors[slot] += BURST
                f.write(f"{s} {bank} {addr}\n")
    return sum(shard_bursts)


def run_kivi4_ref(replay_bin, config_path, work_root, label, shard_bursts, warm_tokens,
                  window=8, stripe_bursts=1):
    wdir = work_root / f"kivi4_{label}_w{window}"
    wdir.mkdir(parents=True, exist_ok=True)
    trace = wdir / "trace.txt"
    write_dense_kivi4_trace(trace, shard_bursts, stripe_bursts=stripe_bursts)
    # 2*1152 B Q + 4*64 B append = 2560 B -> 320 RTL cycles -> causal DRAM trigger 513
    dram = run_ramulator(
        replay_bin, config_path, trace, wdir, window=window,
        append_bursts=4, append_mode="overlap_at:513", issue_mode="shared_pool", append_bank=15,
    )
    # Verified kv_shard_kivi4.sv: 9 cyc/tok compute, 616-cyc Root
    cold_toks = 4096 - warm_tokens
    cold_s0 = cold_toks // 2
    cold_s1 = cold_toks - cold_s0
    rtl = estimate_attn_rtl_500mhz(
        dram, warm_tokens=warm_tokens, selected_cold_tokens=cold_toks,
        shard_cold_tokens=[cold_s0, cold_s1], append_bursts=4,
        overlap_ingress=True, root_cycles=616, cycles_per_token=9,
    )
    return dict(
        category="dense_kivi4",
        label=label,
        window=window,
        stripe_bytes=stripe_bursts * BURST,
        warm_tokens=warm_tokens,
        cold_tokens=cold_toks,
        shard_bursts=shard_bursts,
        dram=dram,
        rtl=rtl,
    )


def run_sparse_job(args):
    (replay_bin, config_path, work_root, meta, cold_indices, layout, order,
     sharding, window, extra_meta_bursts, overlap_ingress) = args
    tag = (f"{meta['family']}_{meta['layer']}_{meta['method']}_{layout}_{order}_"
           f"{sharding}_w{window}_m{extra_meta_bursts}_{'ovl' if overlap_ingress else 'ser'}")
    wdir = work_root / tag
    wdir.mkdir(parents=True, exist_ok=True)
    trace = wdir / "trace.txt"
    tmeta = write_sparse_trace(
        trace, cold_indices, layout=layout, order=order,
        sharding=sharding, extra_meta_bursts=extra_meta_bursts,
    )
    # FP16 ingress: 2*1152 B Q + 768 B append = 3072 B -> 384 RTL cycles -> causal DRAM trigger 615
    amode = "overlap_at:615" if overlap_ingress else "serial_before"
    abank = 15 if overlap_ingress else 13
    dram = run_ramulator(
        replay_bin, config_path, trace, wdir, window=window,
        append_bursts=12, append_mode=amode, issue_mode="shared_pool", append_bank=abank,
    )
    rtl = estimate_attn_rtl_500mhz(
        dram, warm_tokens=FP16_WARM_TOTAL,
        selected_cold_tokens=tmeta["selected_cold_tokens"],
        shard_cold_tokens=tmeta["shard_cold_tokens"],
        append_bursts=12, overlap_ingress=overlap_ingress,
        root_cycles=616, cycles_per_token=12,
    )
    return dict(
        category="sparse_fp16",
        **meta,
        layout=layout,
        order=order,
        sharding=sharding,
        window=window,
        overlap_ingress=overlap_ingress,
        trace_meta=tmeta,
        dram=dram,
        rtl=rtl,
    )


def to_cold(indices):
    return [int(i) - COLD_OFFSET for i in indices]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--indices", type=Path, required=True)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)

    data = json.loads(args.indices.read_text())

    # 1. Dense KIVI-INT4 references (including Codex M3 strict causal + unshared K-tile metadata)
    kivi4_refs = [
        run_kivi4_ref(args.replay, args.config, args.work, "verified_10532", [5266, 5266], 1140, window=8, stripe_bursts=1),
        run_kivi4_ref(args.replay, args.config, args.work, "verified_10532", [5266, 5266], 1140, window=16, stripe_bursts=4),
        run_kivi4_ref(args.replay, args.config, args.work, "m3_noshare_10554", [5277, 5277], 1140, window=8, stripe_bursts=1),
        run_kivi4_ref(args.replay, args.config, args.work, "m3_noshare_10554", [5277, 5277], 1140, window=16, stripe_bursts=4),
        # Strict causal KIVI-INT4: 4 FP16 sinks + 64 FP16 residual tokens = 68 FP16 warm (52,224 B)
        # Remaining SRAM = 209,920 B -> 920 quantized warm -> 988 total warm, 3,108 cold (1,554/shard)
        # 25 K-tiles * 12 meta bursts + ceil(1554*216/64) = 300 + 5,245 = 5,545 bursts/shard = 11,090 total
        run_kivi4_ref(args.replay, args.config, args.work, "m3_causal_res64_11090", [5545, 5545], 988, window=8, stripe_bursts=1),
        run_kivi4_ref(args.replay, args.config, args.work, "m3_causal_res64_11090", [5545, 5545], 988, window=16, stripe_bursts=4),
    ]

    # 2. Build real SmolLM2 sparse replay jobs
    jobs = []
    meta_bursts_quest = int(data["sparse_budgets"]["quest_page_meta_bursts"])  # 2820

    for fam in ("operations", "inventory"):
        layers = data["families"][fam]["layers"]
        for lname in ("layer_0", "layer_10", "layer_20", "layer_29"):
            L = layers[lname]
            is_l0 = (lname == "layer_0")

            # (a) Token-level Oracle Top-K (GQA KV-head shared) at K=878 (byte-matched) & K=939 (25%)
            for bkey in ("k878", "k939"):
                blk = L[bkey]["oracle_token_shared"]
                idx_score = to_cold(blk["score_order"])
                idx_addr = to_cold(blk["addr_order"])

                # Core matrix on all 4 layers (staggered_row8k_64B & page4k_interleaved, sorted & unsorted, w8 & w16)
                layouts = ("contiguous", "page4k_interleaved", "staggered_row8k_64B") if is_l0 else ("page4k_interleaved", "staggered_row8k_64B")
                shardings = ("contiguous", "even_odd") if (is_l0 or bkey == "k878") else ("contiguous",)
                for lay in layouts:
                    for sh in shardings:
                        for ord_name, idxs in (("sorted", idx_addr), ("unsorted", idx_score)):
                            wins = (8, 16) if (is_l0 or (lay == "staggered_row8k_64B" and sh == "contiguous")) else (8,)
                            for w in wins:
                                jobs.append((
                                    args.replay, args.config, args.work,
                                    dict(family=fam, layer=lname, method=f"oracle_shared_{bkey}"),
                                    idxs, lay, ord_name, sh, w, 0, True,
                                ))

                # (b) Per-Q-head all-9-head token union (realistic packed 768 B/tok GQA union)
                u_all = to_cold(L[bkey]["oracle_per_qhead_union"]["all_qhead_token_union_addr_order"])
                for sh in (("contiguous", "even_odd") if is_l0 else ("contiguous",)):
                    for w in ((8, 16) if is_l0 else (8,)):
                        jobs.append((
                            args.replay, args.config, args.work,
                            dict(family=fam, layer=lname, method=f"per_qhead_union_{bkey}"),
                            u_all, "staggered_row8k_64B", "sorted", sh, w, 0, True,
                        ))

                # Also per-KV-head union (token union across 3 KV heads) on layer 0
                if is_l0 and bkey == "k878":
                    u_kv = to_cold(L[bkey]["oracle_per_kvhead"]["token_union_addr_order"])
                    jobs.append((
                        args.replay, args.config, args.work,
                        dict(family=fam, layer=lname, method="per_kvhead_union_k878"),
                        u_kv, "staggered_row8k_64B", "sorted", "contiguous", 8, 0, True,
                    ))

                # (d) H2O Heavy-Hitter (shared)
                if bkey == "k878":
                    h2o_addr = to_cold(L[bkey]["h2o_heavy_hitter_shared"]["addr_order"])
                    h2o_score = to_cold(L[bkey]["h2o_heavy_hitter_shared"]["score_order"])
                    for ord_name, idxs in (("sorted", h2o_addr), ("unsorted", h2o_score)):
                        jobs.append((
                            args.replay, args.config, args.work,
                            dict(family=fam, layer=lname, method="h2o_shared_k878"),
                            idxs, "staggered_row8k_64B", ord_name, "contiguous", 8, 0, True,
                        ))

            # (c) Quest 16-token page-level Top-K
            qblk = L["quest_page16"]
            for qkey, extra_m, mlabel in (
                ("p55_880tok", 0, "quest_p55_880tok_nometa"),
                ("p55_880tok", meta_bursts_quest, "quest_p55_880tok_withmeta"),
                ("p40_640tok_metabudget", meta_bursts_quest, "quest_p40_640tok_metabudget"),
                ("p59_944tok", 0, "quest_p59_944tok_nometa"),
            ):
                q_addr = to_cold(qblk[qkey]["token_indices_addr_order"])
                q_score = to_cold(qblk[qkey]["token_indices_score_order"])
                for ord_name, idxs in (("sorted", q_addr), ("unsorted", q_score)):
                    for lay in (("page4k_interleaved", "staggered_row8k_64B") if is_l0 else ("staggered_row8k_64B",)):
                        for w in ((8, 16) if (is_l0 and lay == "staggered_row8k_64B" and ord_name == "sorted") else (8,)):
                            jobs.append((
                                args.replay, args.config, args.work,
                                dict(family=fam, layer=lname, method=mlabel),
                                idxs, lay, ord_name, "contiguous", w, extra_m, True,
                            ))
                        if is_l0 and lay == "staggered_row8k_64B" and ord_name == "sorted" and qkey in ("p55_880tok", "p40_640tok_metabudget"):
                            jobs.append((
                                args.replay, args.config, args.work,
                                dict(family=fam, layer=lname, method=mlabel),
                                idxs, lay, ord_name, "even_odd", 8, extra_m, True,
                            ))

    print(f"Running {len(jobs)} real SmolLM2 sparse Ramulator replays...")
    with ThreadPoolExecutor(max_workers=6) as pool:
        sparse_runs = list(pool.map(run_sparse_job, jobs))

    # Aggregate 4-layer averages per (family, method, layout, order, sharding, window)
    groups = {}
    for r in sparse_runs:
        gk = (r["family"], r["method"], r["layout"], r["order"], r["sharding"], r["window"])
        groups.setdefault(gk, []).append(r)

    multilayer_summary = []
    for gk, items in sorted(groups.items()):
        if len(items) == 4:
            fam, method, lay, order, sh, w = gk
            multilayer_summary.append(dict(
                family=fam, method=method, layout=lay, order=order, sharding=sh, window=w,
                layers=len(items),
                avg_bursts=round(mean(x["dram"]["completed_reads"] for x in items), 1),
                avg_dram_cycles=round(mean(x["dram"]["elapsed_dram_cycles"] for x in items), 1),
                min_dram_cycles=min(x["dram"]["elapsed_dram_cycles"] for x in items),
                max_dram_cycles=max(x["dram"]["elapsed_dram_cycles"] for x in items),
                avg_GBps=round(mean(x["dram"]["effective_GBps"] for x in items), 3),
                avg_row_hit_pct=round(mean(x["dram"]["row_hit_rate_pct"] for x in items), 2),
                avg_row_conflict_pct=round(mean(x["dram"]["row_conflict_rate_pct"] for x in items), 2),
                avg_shard_tail_dram=round(mean(x["dram"]["shard_tail_dram"] for x in items), 1),
                avg_attn_rtl_cycles=round(mean(x["rtl"]["total_rtl_cycles"] for x in items), 1),
                avg_attn_us=round(mean(x["rtl"]["total_us_at_500mhz"] for x in items), 3),
            ))

    output = dict(
        scope="Real SmolLM2-135M 4K Sparse Top-K FP16 vs Dense KIVI-INT4 under identical Ramulator 2.1 DDR4-1600K x64 (2 shards, 616-cyc Root, causal Q-ingress + Bank-15 append overlap)",
        ramulator_commit="7bead6cb7c4b03e095c6d4769ae3181a8e0bf6da",
        model_revision="12fd25f77366fa6b3b4b768ec3050bf629380bac",
        kivi4_references=kivi4_refs,
        multilayer_4L_summary=multilayer_summary,
        all_sparse_runs=sparse_runs,
    )
    args.out.write_text(json.dumps(output, indent=2) + "\n")

    print("\n=== DENSE KIVI-INT4 REFERENCES (2 shards, staggered + causal overlap) ===")
    for r in kivi4_refs:
        d, t = r["dram"], r["rtl"]
        print(f"  {r['label']:<24} w={r['window']:>2} bursts={d['completed_reads']:>5} "
              f"DRAM={d['elapsed_dram_cycles']:>6} ({d['effective_GBps']:6.3f} GB/s) "
              f"hit={d['row_hit_rate_pct']:5.2f}% conf={d['row_conflict_rate_pct']:4.2f}% "
              f"RTL={t['total_rtl_cycles']:>5} ({t['total_us_at_500mhz']:6.3f} us)")

    print("\n=== 4-LAYER MEAN (operations, w=8, staggered_row8k_64B) ===")
    for m in multilayer_summary:
        if m["family"] == "operations" and m["layout"] == "staggered_row8k_64B" and m["window"] == 8:
            print(f"  {m['method']:<28} {m['order']:<8} {m['sharding']:<10} bursts={m['avg_bursts']:>7.1f} "
                  f"DRAM={m['avg_dram_cycles']:>8.1f} ({m['avg_GBps']:5.2f} GB/s) "
                  f"hit={m['avg_row_hit_pct']:5.1f}% conf={m['avg_row_conflict_pct']:5.1f}% "
                  f"tail={m['avg_shard_tail_dram']:>7.1f} Attn={m['avg_attn_us']:6.2f} us")


if __name__ == "__main__":
    main()
