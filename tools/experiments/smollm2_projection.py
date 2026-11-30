"""Run with project .venv Python, PYTHONPATH=<repo>/src and the pinned checkpoint path."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from compiler.grid_mapper import map_grid
from simulator.system.scalable import run_grid

REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"


def read_tensor(path, name, row=None):
    with path.open("rb") as f:
        header_size = int.from_bytes(f.read(8), "little")
        info = json.loads(f.read(header_size))[name]
        dtype = {"BF16": "<u2", "F32": "<f4", "F16": "<f2"}[info["dtype"]]
        shape = info["shape"] if row is None else info["shape"][1:]
        count = int(np.prod(shape))
        offset = info["data_offsets"][0]
        if row is not None:
            offset += row * count * np.dtype(dtype).itemsize
        f.seek(8 + header_size + offset)
        raw = np.fromfile(f, dtype, count).reshape(shape)
        if info["dtype"] == "BF16":
            return (raw.astype(np.uint32) << 16).view(np.float32)
        return raw.astype(np.float32)


def quantize(a, axis=None):
    scale = np.maximum(np.max(np.abs(a), axis=axis, keepdims=True), 1e-12) / 127
    return np.rint(a / scale).clip(-127, 127).astype(np.int32), scale


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    path = args.checkpoint
    token_id = 1
    embed = read_tensor(path, "model.embed_tokens.weight", token_id)
    norm = read_tensor(path, "model.layers.0.input_layernorm.weight")
    x = embed / np.sqrt(np.mean(embed**2) + 1e-5) * norm
    xq, sx = quantize(x)
    report = dict(model="HuggingFaceTB/SmolLM2-135M-Instruct", revision=REVISION,
                  input_sha256=hashlib.sha256(x.tobytes()).hexdigest(), token_id=token_id, layer=0, results=[])
    for proj in ("k_proj", "v_proj"):
        w = read_tensor(path, f"model.layers.0.self_attn.{proj}.weight")
        wq, sw = quantize(w, axis=1)
        target = wq @ xq
        ref = w @ x
        relative_error = np.linalg.norm(target * sw.ravel() * sx - ref) / np.linalg.norm(ref)
        for placement, reduction in (("compact", "tree"), ("spread", "tree"), ("compact", "central")):
            plan = map_grid(*w.shape, grid=(4, 8), placement=placement, reduction=reduction)
            run = run_grid(plan, wq.tolist(), xq.tolist(), input_window=8)
            if run.y != target.tolist() or run.done_count != 1:
                raise ValueError(f"Incorrect {proj} on plan {plan.digest}")
            report["results"].append(dict(projection=proj, weight_fp32_sha256=hashlib.sha256(w.tobytes()).hexdigest(), shape=list(w.shape), grid=[4,8],
                placement=placement, reduction=reduction, window=8, correct_outputs=len(target),
                relative_l2_error=float(relative_error), input_cycles=run.phases["input_load"],
                total_cycles=run.cycles))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
