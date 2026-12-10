"""Run sequential real SmolLM2 K/V on the same RTL mesh, including host delivery."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from full_gemv_input_window import window_testbench
from smollm2_projection import REVISION, quantize, read_tensor
from tools.rtl import run_mesh_rtl as rtl
from simulator.communication import MemAckPacket, MemWritePacket, TransactionDonePacket
from simulator.communication.scalable import PacketCodec
from simulator.communication.v0_1 import Flit, FlitType

WINDOW = 8
INPUT_SHA256 = "6d20a5d224224c12bb9f18c49555555ba4f82b2dd0c6aaa2152e11c451d5d74f"
WEIGHT_SHA256 = {
    "k": "f31c210454bc31ec7d6d9d4fedaf8ef7e9093a7aeaaf54c72d3dc55214b2b7f6",
    "v": "6bc51e00e838786fbd25e9731226ac0903dba279df187613c12b84fa72a94fa4",
}
WEIGHT_SEQ = 1024


def sha(data):
    return hashlib.sha256(data).hexdigest()


def weight_words(folder):
    return [(int(tile), int(addr, 16), int(value, 16))
            for tile, addr, value in (line.split() for line in
                                      (folder / "weights.txt").read_text().splitlines())]


def emit_weight_packets(words, path):
    # Visit each worker once per address offset, allowing writes to multiple Banks in flight.
    words = sorted(words, key=lambda word: word[1])
    packets = [MemWritePacket(0, tile, 1, addr, 15, seq, value)
               for seq, (tile, addr, value) in enumerate(words, WEIGHT_SEQ)]
    codec = PacketCodec(64)
    with path.open("w") as stream:
        for packet in packets:
            header, payload = codec.pack(packet)
            stream.write(f"{header.data:032x} {payload.data:032x}\n")
    return packets


def prepare(checkpoint, path):
    x = read_tensor(checkpoint, "model.embed_tokens.weight", 1)
    norm = read_tensor(checkpoint, "model.layers.0.input_layernorm.weight")
    x = x / np.sqrt(np.mean(x**2) + 1e-5) * norm
    if sha(x.tobytes()) != INPUT_SHA256:
        raise ValueError("activation differs from the prior SmolLM2 campaign")
    vector = quantize(x)[0].tolist()
    workloads = {}
    for projection, expected_hash in WEIGHT_SHA256.items():
        weights = read_tensor(checkpoint, f"model.layers.0.self_attn.{projection}_proj.weight")
        if sha(weights.tobytes()) != expected_hash:
            raise ValueError(f"{projection} weights differ from the prior campaign")
        matrix = quantize(weights, axis=1)[0].tolist()
        case = dict(name=f"{projection}_proj", m=192, k=576, grid=(1, 32),
                    placement="compact", reduction="tree")
        folder = path / projection
        plan, _, _, inputs = rtl.prepare(case, folder, operands=(matrix, vector))
        packets = emit_weight_packets(weight_words(folder), folder / "weight_packets.txt")
        workloads[projection] = (plan, matrix, vector, packets, inputs)
    assert (path / "k/nodes.txt").read_bytes() == (path / "v/nodes.txt").read_bytes()
    assert (path / "k/masks.txt").read_bytes() == (path / "v/masks.txt").read_bytes()
    return workloads


def testbench(driver_path=None):
    source = window_testbench(rtl.TB.read_text(), WINDOW)
    source = source.replace("task automatic load_inputs;", "task automatic load_inputs(input string filename);")
    source = source.replace('inputs_file=$fopen({case_dir,"/inputs.txt"},"r");\n            load_start=cycle;input_sent=0;',
                            'inputs_file=$fopen({case_dir,"/",filename},"r");\n'
                            '            if (inputs_file==0) $fatal(1,"cannot open packet stream");\n'
                            '            load_start=cycle;input_sent=acks;')
    source = source.replace("if (cycle>250000)", "if (cycle>1000000)")
    before, body = source.split('    initial begin\n        if (!$value$plusargs("CASE_DIR', 1)
    observation = body[body.index("    always @(posedge clk) begin"):]
    driver = (driver_path or Path(__file__).with_suffix(".svh")).read_text()
    return before + driver + observation


def read_csv(path):
    with path.open() as stream:
        yield from csv.DictReader(stream)


def verify_phases(path, workloads):
    """Check wire traffic, Root commit coverage, and Host readback for each phase."""
    codec = PacketCodec(64)
    packets = [Counter() for _ in workloads]
    pending = {}
    for row in read_csv(path / "packets.csv"):
        phase, node = int(row["phase"]), int(row["node"])
        flit = Flit(FlitType(int(row["type"])), int(row["data"], 16))
        key = (phase, node)
        if flit.type == FlitType.HEAD:
            assert key not in pending
            pending[key] = flit
        else:
            parts = [pending.pop(key), flit] if flit.type == FlitType.TAIL else [flit]
            packet = codec.unpack(parts)
            assert packet.dst_tile == node
            packets[phase][packet] += 1
    assert not pending
    windows = [[] for _ in workloads]
    for row in read_csv(path / "input_window.csv"):
        windows[int(row["phase"])].append(row)
    root_words = [{} for _ in workloads]
    for row in read_csv(path / "root_writes.csv"):
        if int(row["node"]) != 0:
            continue
        words = root_words[int(row["phase"])]
        base = (int(row["address"], 16) - 0x2000) // 4
        mask, payload = int(row["mask"], 16), int(row["data"], 16)
        for lane in range(4):
            if mask & (1 << lane):
                assert base + lane not in words, "duplicate Root commit"
                words[base + lane] = rtl.int32_wrap((payload >> (32 * lane)) & 0xFFFFFFFF)
    phases = [{k: int(v) for k, v in row.items()} for row in read_csv(path / "delivery.csv")]
    assert len(phases) == len(workloads)
    assert all(prev["end"] == nxt["start"] for prev, nxt in zip(phases, phases[1:]))
    rows = []
    for phase, (name, (plan, matrix, vector, weights, inputs)) in enumerate(workloads.items()):
        requests = weights + inputs
        expected = Counter(requests)
        # Include every worker/reducer packet and exact payload, independently
        # derived from the original INT8 tensors.
        expected.update(rtl.expected_results(plan, matrix, vector))
        for request in requests:
            expected.update([MemAckPacket(request.dst_tile, 0, 1, request.sequence)])
        observed = packets[phase]
        root_sources = 0
        for _, _, sources in plan.root_ranges:
            root_sources |= sources
        expected.update([TransactionDonePacket(0, 0, 1, plan.m, root_sources)])
        assert observed == expected, (name, list((observed - expected).items())[:2],
                                     list((expected - observed).items())[:2])
        memory = list(read_csv(path / name / "memory.csv"))
        values = [rtl.int32_wrap(int(row["data"], 16)) for row in memory]
        assert [int(row["index"]) for row in memory] == list(range(plan.m))
        assert values == rtl.golden_gemv(matrix, vector)
        assert root_words[phase] == dict(enumerate(values)), "incomplete Root commits"
        phase_events = windows[phase]
        peak = max(int(row["outstanding"]) for row in phase_events)
        assert peak <= WINDOW and int(phase_events[-1]["outstanding"]) == 0
        traces = Counter((row["event"], int(row["node"]), int(row["sequence"])) for row in phase_events)
        assert traces == Counter((event, p.dst_tile, p.sequence) for p in requests for event in ("send", "ack"))
        t = phases[phase]
        first_weight_issue = int(phase_events[0]["cycle"]) if weights else None
        assert t["weight_acks"] == len(weights) and t["input_acks"] == len(inputs)
        assert t["start"] <= t["weight_start"] <= t["input_start"] < t["compute_start"] < t["read_start"] < t["end"]
        rows.append(dict(projection=name, start=t["start"], end=t["end"],
                         first_weight_issue=first_weight_issue,
                         rearm_cycles=t["weight_start"]-t["start"],
                         weight_cycles=t["input_start"]-t["weight_start"],
                         input_cycles=t["compute_start"]-t["input_start"],
                         kernel_cycles=t["read_start"]-t["compute_start"],
                         result_return_cycles=t["end"]-t["read_start"],
                         total_cycles=t["end"]-t["start"], weight_packets=len(weights),
                         input_packets=len(inputs), peak_outstanding=peak,
                         outputs_verified=len(values), workload_sha256=rtl.json_hash(dict(W=matrix,x=vector))))
    return rows


def verify(path, workloads, reuse):
    if reuse:
        plan, matrix, vector, weights, _ = workloads["v"]
        workloads = dict(workloads, v=(plan, matrix, vector, weights, []))
    rows = verify_phases(path, workloads)
    return dict(window=WINDOW, reuse_input=reuse, phases=rows,
                total_cycles=sum(row["total_cycles"] for row in rows),
                first_weight_to_host_cycles=rows[-1]["end"]-rows[0]["first_weight_issue"],
                model_revision=REVISION)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reuse-input", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--sim", type=Path, help="Reuse the executable built from the same generated testbench")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    workloads = prepare(args.checkpoint, output)
    generated = output / "tb_kv_delivery.sv"
    generated.write_text(testbench())
    if args.prepare_only:
        return
    executable = args.sim.resolve() if args.sim else output / "sim"
    # For compatibility with HDL and C++ tools, use a short ASCII output path.
    if args.sim is None:
        rtl.command(["verilator", "--binary", "--timing", "-j", "4", "-Wno-fatal",
                     "-Wno-BLKANDNBLK", "--Mdir", output / "build", "-o", executable,
                     "--top-module", "tb_nmc_mesh_system", *rtl.SOURCES, generated],
                    output, "compile", timeout=900)
    log = rtl.command([executable, f"+CASE_DIR={output}"] +
                      (["+REUSE_INPUT"] if args.reuse_input else []),
                      output, "simulation", timeout=600)
    if "K/V DELIVERY RTL PASS" not in log:
        raise RuntimeError("testbench did not complete the K/V transaction")
    result = verify(output, workloads, args.reuse_input)
    files = [*rtl.SOURCES, rtl.TB, Path(__file__), Path(__file__).with_suffix(".svh"),
             Path(rtl.__file__), Path(__file__).with_name("full_gemv_input_window.py")]
    result["source_sha256"] = {str(path.relative_to(ROOT)): sha(path.read_bytes()) for path in files}
    result["generated_testbench_sha256"] = sha(generated.read_bytes())
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
