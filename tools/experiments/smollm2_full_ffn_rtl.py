"""Verify complete SmolLM2 layer-0 FFN decode with resident gate and streamed up/down."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from timeit import repeat
from unittest.mock import patch

import numpy as np

from smollm2_ffn_burst import PROMPT, Write16, read_commits, read_window, read_wire, words_to_requests
from smollm2_kv_delivery import read_csv, rtl, sha, weight_words
from smollm2_projection import read_tensor, quantize
from simulator.communication.scalable import PacketCodec
from simulator.communication import MemAckPacket, TransactionDonePacket

OPS = ("gate", "up", "down")
W_BASE = 0x8000
GATE_STRIDE = 3456
STREAM_BASE = W_BASE + 8 * GATE_STRIDE
W_END = 0x10000


def load_projections(checkpoint, layer=0):
    result = {}
    for op in OPS:
        weight = read_tensor(checkpoint / "model.safetensors", f"model.layers.{layer}.mlp.{op}_proj.weight")
        assert weight.shape == ((576,1536) if op == "down" else (1536,576))
        data,scales = quantize(weight,axis=1)
        result[op] = data,scales.ravel()
    return result


def dequant(values, weight_scales, input_scale):
    return np.asarray(values,dtype=np.float32) * weight_scales * input_scale


def intermediate(gate, up, weights, scale):
    g = dequant(gate,weights["gate"][1],scale)
    u = dequant(up,weights["up"][1],scale)
    return quantize((g / (1 + np.exp(-g))) * u)


def decode(checkpoint, weights, replies=None):
    """Run cached decode, optionally injecting independently checked RTL outputs."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(2)
    model = AutoModelForCausalLM.from_pretrained(checkpoint,dtype=torch.float32,
                  attn_implementation="eager",local_files_only=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    ids = tokenizer.apply_chat_template([dict(role="user",content=PROMPT)],
              add_generation_prompt=True,tokenize=True,return_tensors="pt")
    records = []
    logits_hashes = []

    def project(x):
        assert x.shape==(1,1,576)
        qx,sx = quantize(x[0,0].numpy())
        if replies is not None:
            answer = replies[len(records)]
            assert np.array_equal(qx,answer["x"]) and np.array_equal(sx,answer["x_scale"])
            records.append(dict(x=answer["x"]))
            output = dequant(answer["down"],weights["down"][1],np.asarray(answer["scale"],dtype=np.float32))
            return torch.from_numpy(output.reshape(1,1,576))
        gate = weights["gate"][0] @ qx
        up = weights["up"][0] @ qx
        qmid,smid = intermediate(gate,up,weights,sx)
        down = weights["down"][0] @ qmid
        records.append(dict(x=qx.tolist(),x_scale=sx.tolist(),mid=qmid.tolist(),
                            mid_scale=smid.tolist(),gate=gate.tolist(),up=up.tolist(),
                            down=np.asarray(down).tolist()))
        return torch.from_numpy(dequant(down,weights["down"][1],smid).reshape(1,1,576))

    tokens = []
    with torch.inference_mode():
        state = model(ids,use_cache=True)
        token = state.logits[:,-1].argmax(dim=-1,keepdim=True)
        tokens.append(int(token.item()))
        with patch.object(model.model.layers[0].mlp,"forward",project):
            for _ in range(2):
                state = model(token,past_key_values=state.past_key_values,use_cache=True)
                logits = state.logits[0,-1]
                logits_hashes.append(sha(logits.numpy().tobytes()))
                token = logits.argmax().reshape(1,1)
                tokens.append(int(token.item()))
    host_ns = 0
    if replies is None:
        # This times the actual host transform only. Mesh transfers are timed in RTL.
        case=records[0]
        gate, up = (np.asarray(case[name],dtype=np.int32) for name in ("gate","up"))
        sx=np.asarray(case["x_scale"],dtype=np.float32)
        host_ns = round(median(repeat(lambda: intermediate(gate,up,weights,sx), number=1000, repeat=5))*1e6)
    return dict(prompt=PROMPT,prompt_tokens=int(ids.shape[1]),tokens=tokens,records=records,
                logits_sha256=logits_hashes,swiglu_host_ns=host_ns)


def mark_shared_inputs(out, phases, *, enabled=True):
    """Keep input SRAM contents when the next band has identical activation writes."""
    active_step = None
    active_inputs = None
    for i, meta in enumerate(phases):
        phase = out / f"phase_{i}"
        marker = phase / "reuse_inputs"
        inputs = (phase / "inputs.txt").read_bytes()
        reuse = (
            enabled and meta["op"] in ("gate", "up") and meta["step"] == active_step
            and inputs == active_inputs
        )
        if reuse:
            marker.touch()
        else:
            marker.unlink(missing_ok=True)
            active_step = meta["step"]
            active_inputs = inputs
        meta["reuse_inputs"] = reuse


def prepare(checkpoint, trace, out, reload, *, share_inputs=False):
    trace_data=json.loads(trace.read_text())
    weights=load_projections(checkpoint,trace_data.get("layer",0))
    codec=PacketCodec(64)
    phases=[]
    workers = set(rtl.map_grid(192,576,grid=(4,8),placement="compact",reduction="tree").workers)
    out.mkdir(parents=True,exist_ok=True)
    for step in ([1] if reload else [0,1]):
        item=trace_data["records"][step]
        for op in OPS:
            matrix=weights[op][0]
            vector=item["mid"] if op=="down" else item["x"]
            band_rows=64 if op=="down" else 192
            m,k=matrix.shape
            for band,begin in enumerate(range(0,m,band_rows)):
                phase=out/f"phase_{len(phases)}"
                cfg=dict(name=f"token_{step}_{op}_{band}",m=band_rows,k=k,grid=(4,8),
                         placement="compact",reduction="tree")
                plan,_,_,_=rtl.prepare(cfg,phase,operands=(matrix[begin:begin+band_rows].tolist(),vector))
                assert set(plan.workers)==workers
                base = W_BASE+band*GATE_STRIDE if op=="gate" else STREAM_BASE
                slot_end=base+GATE_STRIDE if op=="gate" else W_END
                words=weight_words(phase)
                assert max(base+offset+4 for _,offset,_ in words)<=slot_end
                requests = (words_to_requests([(tile,base+addr,value) for tile,addr,value in words],16)
                            if reload or step==0 or op!="gate" else [])
                with (phase/"weight_packets.txt").open("w") as f:
                    for p in requests:
                        assert isinstance(p,Write16)
                        header,payload=p.pack(codec)
                        f.write(f"{header.data:032x} {payload.data:032x}\n")
                (phase/"weight_base.hex").write_text(f"{base:04x}\n")
                phases.append(dict(step=step,op=op,begin=begin,rows=band_rows,base=base,
                                   writes=len(requests),plan_sha256=plan.digest))
    mark_shared_inputs(out, phases, enabled=share_inputs)
    (out/"schedule.txt").write_text("\n".join(map(str,[len(phases),*[p["writes"] for p in phases]]))+"\n")
    (out/"phases.json").write_text(json.dumps(phases,indent=2)+"\n")
    print(f"Prepared {out.name}: {len(phases)} phases, {sum(p['writes'] for p in phases)} bursts",flush=True)


def verify(checkpoint, trace, out):
    capture = json.loads(trace.read_text())
    weights = load_projections(checkpoint,capture.get("layer",0))
    phases=json.loads((out/"phases.json").read_text())
    timings=[{k:int(v) for k,v in r.items()} for r in read_csv(out/"delivery.csv")]
    dram=[{k:int(v) for k,v in r.items()} for r in read_csv(out/"dram.csv")]
    assert len(phases)==len(timings)==len(dram)
    assert all(a["end"]==b["start"] for a,b in zip(timings,timings[1:]))
    packets=read_wire(out/"packets.csv",phases)
    commits=read_commits(out/"root_writes.csv",phases)
    window,_=read_window(out/"input_window.csv",phases)
    values={}
    active_input = None
    rows=[]
    for i,(meta,t,d) in enumerate(zip(phases,timings,dram)):
        folder=out/f"phase_{i}"
        workload=json.loads((folder/"workload.json").read_text())
        case=json.loads((folder/"case.json").read_text())
        plan=rtl.map_grid(**{key:case[key] for key in ("m","k","grid","placement","reduction")})
        assert plan.digest==meta["plan_sha256"]
        step,op,begin,m,base=(meta[k] for k in ("step","op","begin","rows","base"))
        item=capture["records"][step]
        x=workload["x"]
        expected_input=item["mid"] if op=="down" else item["x"]
        assert x==expected_input
        if op=="down" and begin==0:
            mid,scale=intermediate(values[step,"gate"],values[step,"up"],weights,np.asarray(item["x_scale"],dtype=np.float32))
            assert np.array_equal(mid,x) and np.array_equal(scale,item["mid_scale"])
        w=workload["W"]
        assert w==weights[op][0][begin:begin+m].tolist()
        input_packets=rtl.inputs_for(plan,x)
        reuse = meta.get("reuse_inputs", False)
        assert (folder / "reuse_inputs").is_file() == reuse
        if reuse:
            assert op in ("gate", "up") and (step, input_packets) == active_input
            input_packets = []
        else:
            active_input = (step, input_packets)
        writes=words_to_requests([(tile,base+addr,v) for tile,addr,v in weight_words(folder)],16) if meta["writes"] else []
        all_requests=writes+input_packets
        expected=Counter(all_requests)
        expected.update(rtl.expected_results(plan,w,x))
        expected.update(MemAckPacket(p.dst_tile,0,1,p.sequence) for p in all_requests)
        root_sources=0
        for _,_,bits in plan.root_ranges:
            root_sources|=bits
        expected.update([TransactionDonePacket(0,0,1,m,root_sources)])
        assert packets[i]==expected and window[i]==Counter((kind,p.dst_tile,p.sequence)
                                               for p in all_requests for kind in ("send","ack"))
        memory=list(read_csv(folder/"memory.csv"))
        y=[rtl.int32_wrap(int(r["data"],16)) for r in memory]
        assert [int(r["index"]) for r in memory]==list(range(m))
        assert y==item[op][begin:begin+m]==rtl.golden_gemv(w,x)
        assert commits[i]==dict(enumerate(y))
        combined=values.setdefault((step,op),[])
        assert len(combined)==begin
        combined.extend(y)
        assert t["weight_acks"]==len(writes) and t["input_acks"]==len(input_packets)
        assert d["source_bytes"]==16*len(writes) and d["bytes_per_cycle"]==8
        start, weight_start, input_start, compute_start, read_start, end = (
            t[key] for key in ("start", "weight_start", "input_start", "compute_start", "read_start", "end"))
        assert start <= weight_start <= input_start <= compute_start < read_start < end
        assert reuse or input_start < compute_start
        rows.append(dict(meta, cycles=end-start, weight_cycles=input_start-weight_start,
                        activation_cycles=compute_start-input_start, kernel_cycles=read_start-compute_start,
                        return_cycles=end-read_start, rearm_cycles=weight_start-start,
                        activation_payload_bytes=sum(p.wstrb.bit_count() for p in input_packets),
                        result_payload_bytes=m*4))
    replies=[]
    result=[]
    for step in sorted({p["step"] for p in phases}):
        selected=[p for p in rows if p["step"]==step]
        totals={key:sum(row[key] for row in selected) for key in
                ("cycles","weight_cycles","activation_cycles","kernel_cycles","return_cycles",
                 "rearm_cycles","activation_payload_bytes","result_payload_bytes","writes")}
        op_vectors = {op: values[step, op] for op in OPS}
        assert [len(op_vectors[op]) for op in OPS] == [1536, 1536, 576]
        hashes = {op: sha(np.asarray(y, dtype="<i4").tobytes()) for op, y in op_vectors.items()}
        result.append(dict(step=step, token_id=capture["tokens"][step], output_sha256=hashes, **totals))
        item = capture["records"][step]
        replies.append(dict(step=step, x=item["x"], x_scale=item["x_scale"],
                            down=op_vectors["down"], scale=item["mid_scale"]))
    (out/"summaries.json").write_text(json.dumps(dict(tokens=result,phases=rows,replies=replies),indent=2)+"\n")
    print(json.dumps(result,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    for name in ("capture","prepare","verify","inject"):
        command=sub.add_parser(name)
        command.add_argument("checkpoint",type=Path)
        command.add_argument("trace",type=Path)
        if name!="capture":
            command.add_argument("output",type=Path)
        if name=="prepare":
            command.add_argument("--reload",action="store_true")
            command.add_argument("--share-inputs", action="store_true",
                                 help="Reuse identical gate/up activation packets within each token")
    mark = sub.add_parser("mark-shared", help="Mark input reuse in an already prepared case")
    mark.add_argument("output", type=Path)
    args=p.parse_args()
    if args.command=="mark-shared":
        path = args.output / "phases.json"
        phases = json.loads(path.read_text())
        mark_shared_inputs(args.output, phases)
        path.write_text(json.dumps(phases, indent=2) + "\n")
        print(f"Marked {sum(meta['reuse_inputs'] for meta in phases)} of {len(phases)} phases")
    elif args.command=="capture":
        result=decode(args.checkpoint,load_projections(args.checkpoint))
        args.trace.write_text(json.dumps(result,indent=2)+"\n")
    elif args.command=="prepare":
        prepare(args.checkpoint,args.trace,args.output,args.reload,share_inputs=args.share_inputs)
    elif args.command=="verify":
        verify(args.checkpoint,args.trace,args.output)
    else:
        replies=json.loads((args.output/"summaries.json").read_text())["replies"]
        actual=decode(args.checkpoint,load_projections(args.checkpoint),replies)
        prior=json.loads(args.trace.read_text())
        assert actual["tokens"]==prior["tokens"] and actual["logits_sha256"]==prior["logits_sha256"]
        record=dict(tokens=actual["tokens"],logits_sha256=actual["logits_sha256"],rtl_replay=True)
        (args.output/"decode_verified.json").write_text(json.dumps(record,indent=2)+"\n")
        print("Actual RTL FFN results reinjected into two cached decode steps; logits match exactly.")


if __name__=="__main__":
    main()
