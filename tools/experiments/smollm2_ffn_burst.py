"""Prepare and verify true SmolLM2 gate_proj delivery on the 64-Tile RTL mesh."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

from smollm2_kv_delivery import WEIGHT_SEQ, WINDOW, read_csv, rtl, sha, weight_words
from smollm2_projection import REVISION, quantize, read_tensor
from simulator.communication import MemAckPacket, MemWritePacket, TransactionDonePacket
from simulator.communication.scalable import PacketCodec
from simulator.communication.v0_1 import Flit, FlitType

PROMPT = "Name one advantage of local processing."
WEIGHT_NAME = "model.layers.0.mlp.gate_proj.weight"
M, K, ROW_BATCH = 1536, 576, 192
BURST_OPCODE = 5


@dataclass(frozen=True)
class Write16:
    dst_tile: int
    sequence: int
    local_addr: int
    payload: int

    def pack(self, codec):
        head, _ = codec.pack(MemWritePacket(
            0, self.dst_tile, 1, self.local_addr, 15, self.sequence, 0))
        return Flit(FlitType.HEAD, head.data & ~15 | BURST_OPCODE), Flit(FlitType.TAIL, self.payload)


def capture_sequence(checkpoint, steps):
    """Return the actual gate-projection activations from cached decode."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(2)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float32, attn_implementation="eager", local_files_only=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    ids = tokenizer.apply_chat_template(
        [dict(role="user", content=PROMPT)], add_generation_prompt=True,
        tokenize=True, return_tensors="pt")
    vectors = []
    records = []

    def observe(_module, inputs):
        assert inputs[0].shape == (1, 1, K)
        vectors.append(inputs[0][0, 0].numpy().copy())

    with torch.inference_mode():
        state = model(ids, use_cache=True)
        token = state.logits[:, -1].argmax(dim=-1, keepdim=True)
        handle = model.model.layers[0].mlp.gate_proj.register_forward_pre_hook(observe)
        try:
            for _ in range(steps):
                result = model(token, past_key_values=state.past_key_values, use_cache=True)
                next_token = result.logits[:, -1].argmax(dim=-1, keepdim=True)
                records.append(dict(prompt=PROMPT, prompt_tokens=ids.shape[1], input_token_id=int(token.item()),
                                    next_token_id=int(next_token.item()), activation=vectors[-1].tolist()))
                state, token = result, next_token
        finally:
            handle.remove()
    assert len(vectors) == steps
    return records


def capture(checkpoint):
    return capture_sequence(checkpoint, 1)[0]


def words_to_requests(words, write_bytes):
    """Interleave Worker banks in address-major order for both protocols."""
    if write_bytes == 4:
        return [MemWritePacket(0, tile, 1, address, 15, sequence, value)
                for sequence, (tile, address, value) in enumerate(
                    sorted(words, key=lambda item: item[1]), WEIGHT_SEQ)]
    by_address = {}
    for tile, address, value in words:
        base = address & ~15
        by_address.setdefault((tile, base), {})[address] = value
    requests = []
    for sequence, ((tile, base), chunk) in enumerate(
            sorted(by_address.items(), key=lambda item: item[0][1]), WEIGHT_SEQ):
        addresses = range(base, base + 16, 4)
        assert set(addresses) == set(chunk) and valid_burst_address(base)
        payload = sum(chunk[address] << (32 * i) for i, address in enumerate(addresses))
        requests.append(Write16(tile, sequence, base, payload))
    return requests


def prepare(checkpoint, activation, output, write_bytes):
    meta = json.loads(activation.read_text())
    x = np.asarray(meta.pop("activation"), dtype=np.float32)
    weights = read_tensor(checkpoint / "model.safetensors", WEIGHT_NAME)
    if x.shape != (K,) or weights.shape != (M, K):
        raise ValueError("unexpected gate weight or activation shape")
    matrix = quantize(weights, axis=1)[0].tolist()
    vector = quantize(x)[0].tolist()
    output.mkdir(parents=True, exist_ok=True)
    meta.update(revision=REVISION, weight_name=WEIGHT_NAME, write_bytes=write_bytes,
                weight_fp32_sha256=sha(weights.tobytes()), activation_fp32_sha256=sha(x.tobytes()),
                weight_int8_sha256=sha(np.asarray(matrix, dtype=np.int8).tobytes()),
                x_int8_sha256=sha(np.asarray(vector, dtype=np.int8).tobytes()),
                logical_workload_sha256=rtl.json_hash(dict(W=matrix, x=vector)))
    codec = PacketCodec(64)
    counts = []
    for phase, begin in enumerate(range(0, M, ROW_BATCH)):
        folder = output / f"phase_{phase}"
        case = dict(name=f"gate_proj_{begin}", m=ROW_BATCH, k=K, grid=(4, 8),
                    placement="compact", reduction="tree")
        rtl.prepare(case, folder, operands=(matrix[begin:begin + ROW_BATCH], vector))
        words = weight_words(folder)
        requests = words_to_requests(words, write_bytes)
        with (folder / "weight_packets.txt").open("w") as stream:
            for request in requests:
                header, payload = (request.pack(codec) if isinstance(request, Write16)
                                   else codec.pack(request))
                stream.write(f"{header.data:032x} {payload.data:032x}\n")
        assert len(requests) * write_bytes == len(words) * 4 == ROW_BATCH * K
        counts.append(len(requests))
    (output / "schedule.txt").write_text("\n".join(map(str, [len(counts), *counts])) + "\n")
    (output / "ffn_workload.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Prepared {M}x{K}, {len(counts)} phases, {sum(counts)} writes of {write_bytes} B",
          flush=True)


def valid_burst_address(base):
    return base % 16 == 0 and (0 <= base <= 0x0FF0 or 0x8000 <= base <= 0xFFF0)


def decode_packet(codec, flits):
    if flits[0].data & 15 != BURST_OPCODE:
        return codec.unpack(flits)
    header, payload = flits
    base = header.data >> 44 & 65535
    assert header.type == FlitType.HEAD and payload.type == FlitType.TAIL
    assert header.data >> 80 == 0 and header.data >> 36 & 255 == 0
    assert header.data >> 4 & 255 == 0
    assert header.data >> 20 & 65535 == 1 and header.data >> 60 & 15 == 15
    assert valid_burst_address(base)
    return Write16(header.data >> 12 & 255, header.data >> 64 & 65535, base, payload.data)


def read_wire(path, phases):
    codec = PacketCodec(64)
    packets = [Counter() for _ in phases]
    pending = {}
    for row in read_csv(path):
        phase, node = int(row["phase"]), int(row["node"])
        flit = Flit(FlitType(int(row["type"])), int(row["data"], 16))
        key = (phase, node)
        if flit.type == FlitType.HEAD:
            assert key not in pending
            pending[key] = flit
            continue
        flits = [pending.pop(key), flit] if flit.type == FlitType.TAIL else [flit]
        packet = decode_packet(codec, flits)
        assert packet.dst_tile == node
        packets[phase][packet] += 1
    assert not pending
    return packets


def read_commits(path, phases):
    output = [{} for _ in phases]
    for row in read_csv(path):
        if int(row["node"]) != 0:
            continue
        index = (int(row["address"], 16) - 0x2000) // 4
        mask = int(row["mask"], 16)
        payload = int(row["data"], 16)
        words = output[int(row["phase"])]
        for lane in range(4):
            if mask >> lane & 1:
                assert index + lane not in words, "duplicate Root commit"
                words[index + lane] = rtl.int32_wrap(payload >> (32 * lane) & 0xFFFFFFFF)
    return output


def read_window(path, phases):
    traces = [Counter() for _ in phases]
    outstanding = [0 for _ in phases]
    peaks = [0 for _ in phases]
    for row in read_csv(path):
        phase = int(row["phase"])
        event = row["event"]
        assert event in ("send", "ack")
        key = (int(row["node"]), int(row["sequence"]))
        traces[phase][event, *key] += 1
        assert traces[phase][event, *key] == 1, "duplicate request or ACK"
        if event == "ack":
            assert traces[phase]["send", *key] == 1, "ACK before its request"
        outstanding[phase] += 1 if event == "send" else -1
        assert 0 <= outstanding[phase] == int(row["outstanding"]) <= WINDOW
        peaks[phase] = max(peaks[phase], outstanding[phase])
    assert not any(outstanding)
    return traces, peaks


def verify(output):
    meta = json.loads((output / "ffn_workload.json").read_text())
    phases = [{k: int(v) for k, v in row.items()} for row in read_csv(output / "delivery.csv")]
    bands = M // ROW_BATCH
    bases = meta.get("weight_bases", [0] * bands)
    preload_phases = meta.get("preload_phases", bands)
    assert len(phases) == len(bases)
    assert all(a["end"] == b["start"] for a, b in zip(phases, phases[1:]))
    wire = read_wire(output / "packets.csv", phases)
    commits = read_commits(output / "root_writes.csv", phases)
    traces, peaks = read_window(output / "input_window.csv", phases)
    rows, all_values = [], []
    for i, timing in enumerate(phases):
        folder = output / f"phase_{i}"
        workload = json.loads((folder / "workload.json").read_text())
        matrix, vector = workload["W"], workload["x"]
        case = json.loads((folder / "case.json").read_text())
        plan = rtl.map_grid(**{key: case[key] for key in ("m", "k", "grid", "placement", "reduction")})
        words = [(tile, address + bases[i], value) for tile, address, value in weight_words(folder)]
        weights = words_to_requests(words, meta["write_bytes"]) if i < preload_phases else []
        inputs = rtl.inputs_for(plan, vector)
        requests = weights + inputs
        expected = Counter(requests)
        expected.update(rtl.expected_results(plan, matrix, vector))
        expected.update(MemAckPacket(p.dst_tile, 0, 1, p.sequence) for p in requests)
        root_sources = 0
        for _, _, sources in plan.root_ranges:
            root_sources |= sources
        expected.update([TransactionDonePacket(0, 0, 1, plan.m, root_sources)])
        assert wire[i] == expected, (i, list((expected - wire[i]).items())[:2],
                                     list((wire[i] - expected).items())[:2])
        assert traces[i] == Counter((event, p.dst_tile, p.sequence)
                                    for p in requests for event in ("send", "ack"))
        memory = list(read_csv(folder / "memory.csv"))
        values = [rtl.int32_wrap(int(row["data"], 16)) for row in memory]
        assert [int(row["index"]) for row in memory] == list(range(ROW_BATCH))
        assert values == rtl.golden_gemv(matrix, vector) == workload["golden"]
        assert commits[i] == dict(enumerate(values))
        all_values.extend(values)
        assert timing["weight_acks"] == len(weights) and timing["input_acks"] == len(inputs)
        a, b, c, d, e, f = (timing[k] for k in
            ("start", "weight_start", "input_start", "compute_start", "read_start", "end"))
        assert a <= b <= c < d < e < f and (c > b) == bool(weights)
        band = i % bands
        rows.append(dict(row_begin=band*ROW_BATCH, row_end=(band+1)*ROW_BATCH, total_cycles=f-a,
                         rearm_cycles=b-a, weight_cycles=c-b, input_cycles=d-c, kernel_cycles=e-d,
                         result_return_cycles=f-e, peak_outstanding=peaks[i],
                         weight_packets=len(weights), weight_useful_bytes=ROW_BATCH*K if weights else 0,
                         weight_padded_bytes=len(weights)*meta["write_bytes"]))
    result = dict(meta, phase_timings=rows, outputs_verified=len(all_values),
                  output_sha256=sha(np.asarray(all_values, dtype="<i4").tobytes()))
    for metric in ("total_cycles", "weight_cycles", "input_cycles", "kernel_cycles",
                   "result_return_cycles", "rearm_cycles", "weight_packets", "weight_useful_bytes",
                   "weight_padded_bytes"):
        result[metric] = sum(row[metric] for row in rows)
    (output / "ffn_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in (
        "write_bytes", "total_cycles", "weight_cycles", "outputs_verified")}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    take = commands.add_parser("capture")
    take.add_argument("checkpoint", type=Path)
    take.add_argument("activation", type=Path)
    setup = commands.add_parser("prepare")
    setup.add_argument("checkpoint", type=Path)
    setup.add_argument("activation", type=Path)
    setup.add_argument("output", type=Path)
    setup.add_argument("--write-bytes", type=int, choices=(4, 16), required=True)
    check = commands.add_parser("verify")
    check.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "capture":
        args.activation.write_text(json.dumps(capture(args.checkpoint), indent=2) + "\n")
    elif args.command == "prepare":
        prepare(args.checkpoint, args.activation, args.output, args.write_bytes)
    else:
        verify(args.output)


if __name__ == "__main__":
    main()
