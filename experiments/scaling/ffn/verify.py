"""Check the real FFN oracle, weight routing, budget, and critical-path timing."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from fixture import GATEWAYS, WEIGHT_SEQUENCE_BASE, distance
from smollm2_ffn_burst import read_commits, read_window, read_wire, words_to_requests
from smollm2_full_ffn_rtl import intermediate, load_projections
from smollm2_kv_delivery import read_csv, rtl, sha, weight_words
from simulator.communication import MemAckPacket, TransactionDonePacket


def read(path):
    return json.loads(path.read_text())


def ints(path):
    return [{key: int(value) for key, value in row.items()} for row in read_csv(path)]


def expected_weights(case, phases):
    for i, row in enumerate(phases):
        base = row["base"]
        words = [(tile, address + base, data)
                 for tile, address, data in weight_words(case / f"phase_{i}")]
        writes = words_to_requests(words, 16)
        assert len(writes) == row["writes"]
        seq = WEIGHT_SEQUENCE_BASE + (i % 2) * 8192
        yield [replace(write, sequence=seq + j) for j, write in enumerate(writes)]


def verify(checkpoint, case, local_ingress, pingpong, staging_bytes=16):
    capture = read(case / "capture.json")
    assert capture.get("layer", 0) == 0
    weights = load_projections(checkpoint)
    phases = read(case / "phases.json")
    packets = read_wire(case / "packets.csv", phases)
    commits = read_commits(case / "root_writes.csv", phases)
    window, peaks = read_window(case / "input_window.csv", phases)
    timing = ints(case / "delivery.csv")
    dram = ints(case / "dram.csv")
    traffic = ints(case / "traffic.csv")
    assert len(phases) == len(timing) == len(dram) == 25
    assert len(traffic) == 64
    assert all(a["end"] == b["start"] for a, b in zip(timing, timing[1:]))
    assert len({row["step"] for row in phases}) == 1
    step = phases[0]["step"]
    sample = capture["records"][step]

    all_weights = list(expected_weights(case, phases))
    active_inputs = None
    result = {"gate": [], "up": [], "down": []}
    ablation = []
    srcs = Counter()
    predicted_req_hops = 0
    predicted_ack_hops = 0

    for i, (meta, cycles, source) in enumerate(zip(phases, timing, dram, strict=True)):
        path = case / f"phase_{i}"
        config = read(path / "case.json")
        plan = rtl.map_grid(**{key: config[key] for key in ("m", "k", "grid", "placement", "reduction")})
        assert plan.digest == meta["plan_sha256"]
        workload = read(path / "workload.json")
        w, x = workload["W"], workload["x"]
        name, begin, size = meta["op"], meta["begin"], meta["rows"]
        assert w == weights[name][0][begin:begin + size].tolist()
        assert x == sample["mid" if name == "down" else "x"]
        if name == "down" and begin == 0:
            mid, scale = intermediate(result["gate"], result["up"], weights,
                                      np.asarray(sample["x_scale"], dtype=np.float32))
            assert np.array_equal(mid, x) and np.array_equal(scale, sample["mid_scale"])
        inputs = rtl.inputs_for(plan, x)
        assert all(packet.sequence < WEIGHT_SEQUENCE_BASE for packet in inputs)
        if meta["reuse_inputs"]:
            assert name in ("gate", "up") and inputs == active_inputs
            inputs = []
        else:
            active_inputs = inputs

        delivered_weights = list(all_weights[i]) if (not pingpong or i == 0) else []
        if pingpong and i + 1 < len(phases):
            delivered_weights += all_weights[i + 1]
        requests = delivered_weights + inputs
        expected = Counter(requests)
        expected.update(rtl.expected_results(plan, w, x))
        expected.update(MemAckPacket(p.dst_tile, 0, 1, p.sequence) for p in requests)
        sources = 0
        for _, _, mask in plan.root_ranges:
            sources |= mask
        expected[TransactionDonePacket(0, 0, 1, size, sources)] += 1
        assert packets[i] == expected, (i, list((expected - packets[i]).items())[:1])
        assert window[i] == Counter((event, p.dst_tile, p.sequence)
                                    for p in requests for event in ("send", "ack")), i

        readback = list(read_csv(path / "memory.csv"))
        y = [rtl.int32_wrap(int(row["data"], 16)) for row in readback]
        assert [int(row["index"]) for row in readback] == list(range(size))
        assert y == sample[name][begin:begin + size] == rtl.golden_gemv(w, x), i
        assert commits[i] == dict(enumerate(y)), i
        assert len(result[name]) == begin
        result[name].extend(y)
        assert cycles["weight_acks"] == len(delivered_weights)
        assert cycles["input_acks"] == len(inputs)
        assert source["source_bytes"] == 16 * len(delivered_weights)
        assert source["bytes_per_cycle"] == 8 and source["max_staged_payload_bytes"] == staging_bytes

        start, ws, xs, gs, rs, re, end = (
            cycles[k] for k in ("start", "weight_start", "input_start", "compute_start",
                                "read_start", "read_end", "end"))
        ps, pe = cycles["prefetch_start"], cycles["prefetch_end"]
        assert start <= ws <= xs <= gs < rs < re <= end
        assert gs <= ps <= pe <= end
        assert end == max(re, pe)
        exposed = xs - ws + end - re
        assert cycles["weight_wait"] == exposed
        ablation.append(dict(
            phase=i, cycles=end - start, weight_wait_cycles=exposed,
            prefetch_hidden_cycles=min(pe, re) - ps if pe > ps else 0,
            kernel_cycles=rs - gs, readback_cycles=re - rs,
            activation_cycles=gs - xs, rearm_cycles=ws - start,
            source_bytes=source["source_bytes"],
        ))

        for p in delivered_weights:
            ingress = min(GATEWAYS, key=lambda g: distance(g, p.dst_tile)) if local_ingress else 0
            predicted_req_hops += 2 * distance(ingress, p.dst_tile)
            predicted_ack_hops += distance(p.dst_tile, 0)
            srcs[ingress] += 1

    req_hops = sum(row["request_hops"] for row in traffic)
    ack_hops = sum(row["ack_hops"] for row in traffic)
    observed_srcs = {row["node"]: row["injected_packets"] for row in traffic if row["injected_packets"]}
    assert req_hops == predicted_req_hops, (req_hops, predicted_req_hops)
    assert ack_hops == predicted_ack_hops, (ack_hops, predicted_ack_hops)
    assert observed_srcs == srcs, (observed_srcs, srcs)
    assert [len(result[op]) for op in ("gate", "up", "down")] == [1536, 1536, 576]
    totals = {key: sum(row[key] for row in ablation) for key in ablation[0] if key != "phase"}
    assert totals["cycles"] == sum(totals[key] for key in (
        "weight_wait_cycles", "kernel_cycles", "readback_cycles", "activation_cycles", "rearm_cycles"))
    assert totals["source_bytes"] == 2_654_208
    checks = {"phase_count": len(phases), "numeric_outputs_checked": sum(map(len, result.values())),
              "output_sha256": {op: sha(np.asarray(y, dtype="<i4").tobytes()) for op, y in result.items()},
              "max_outstanding": max(peaks), "shared_source_bytes_per_cycle": 8,
              "measured_injected_weight_packets": observed_srcs,
              "measured_weight_request_flit_hops": req_hops,
              "measured_weight_ack_flit_hops": ack_hops,
              "measured_weight_total_flit_hops": req_hops + ack_hops}
    report = dict(layer=capture.get("layer", 0), token=sample.get("token_id", capture["tokens"][step]),
                  local_ingress=local_ingress, pingpong=pingpong, **checks, **totals,
                  phases=ablation)
    (case / "verified.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "phases"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("case", type=Path)
    parser.add_argument("--local-ingress", action="store_true")
    parser.add_argument("--pingpong", action="store_true")
    parser.add_argument("--staging-bytes", type=int, choices=(16, 24), default=16)
    args = parser.parse_args()
    verify(args.checkpoint, args.case, args.local_ingress, args.pingpong, args.staging_bytes)
