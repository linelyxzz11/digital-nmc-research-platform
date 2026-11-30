"""Run a stage with the model checkpoint, output directory and project sources on PYTHONPATH."""
import argparse
import json
import tempfile
import sys
from pathlib import Path

import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from compiler.mapping_search import catalogue, search
from simulator.system.central_comparison import run_comparison
from simulator.system.scalable import run_grid
from smollm2_projection import quantize, read_tensor
from tools.rtl import run_mesh_rtl as rtl
from tools.experiments.full_gemv_input_window import window_testbench, validate_window


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n')


def workloads(checkpoint):
    x = read_tensor(checkpoint, 'model.embed_tokens.weight', 1)
    x = x / np.sqrt(np.mean(x**2) + 1e-5) * read_tensor(checkpoint, 'model.layers.0.input_layernorm.weight')
    x = quantize(x)[0]
    for label in ('k_proj', 'v_proj'):
        w = quantize(read_tensor(checkpoint, f'model.layers.0.self_attn.{label}.weight'), axis=1)[0]
        yield label, w.tolist(), x.tolist(), (w @ x).tolist()


def mapping(w, x, golden):
    c = catalogue(192, 576)
    selected = search(192, 576, w, x, candidates=c, input_window=8, exact_budget=1)
    adapted = search(192, 576, w, x, policy='unindp-adapted', placements=('compact',),
                     input_window=8, exact_budget=1)
    rows = []
    for p in c.plans:
        r = run_grid(p, w, x, input_window=8)
        assert r.y == golden and r.done_count == 1
        rows.append(dict(grid=p.grid, placement=p.placement, reduction=p.reduction,
                         sha=p.digest, cycles=r.cycles, input=r.phases['input_load']))
    return dict(selected=selected.plan.digest, adapted_compact=adapted.plan.digest, candidates=sorted(rows,key=lambda r:r['cycles']),
                rejected=c.rejected, ranking=[r['plan_sha256'] for r in selected.ranking])


def architecture(w, x, golden):
    # 6 rows per Worker would occupy 8 padded lanes x 576 B = 4608 B.
    # Use identical independent row batches on both architectures.
    rows = []
    for start, end in [(0,128),(128,192)]:
        for arch in ('nmc','central'):
            cfg = dict(central_entries=[36,37,44,45], central_tile=36) if arch=='central' else {}
            r = run_comparison(w[start:end],x,architecture=arch,weight_packet_bytes=128,
                               prefetch_packets=1,**cfg)
            assert r['y']==golden[start:end] and r['golden_ok']
            rows.append(dict(architecture=arch, rows=[start,end], **{k:r[k] for k in (
                'total_cycles','flit_hops','network_payload_bytes','input_ready_cycle','workers')}))
    return rows


def hardware(label, w, x, out):
    mapping_data=json.loads((out/f'{label}_mapper.json').read_text())
    rows=mapping_data['candidates']
    fixed=next(r for r in rows if r['grid']==[4,8] and r['placement']=='compact' and r['reduction']=='tree')
    best=next(r for r in rows if r['sha']==mapping_data['selected'])
    # Measure the predictor selection, fixed baseline and oracle if distinct.
    for sha in dict.fromkeys([fixed['sha'],best['sha'],rows[0]['sha']]):
        row=next(r for r in rows if r['sha']==sha)
        case=dict(name=f'{label}_{sha[:12]}', m=192,k=576,expected_plan_sha256=sha,
                  **{k:row[k] for k in ('grid','placement','reduction')})
        folder=out/case['name']
        p,_,_,inputs=rtl.prepare(case,folder,operands=(w,x))
        # Icarus can corrupt non-ASCII +CASE_DIR arguments on macOS.
        with tempfile.TemporaryDirectory(dir='/tmp') as short:
            alias=Path(short)/'case'
            alias.symlink_to(folder, target_is_directory=True)
            log=rtl.command(['vvp',out/'mesh.vvp',f'+CASE_DIR={alias}'],folder,'simulation',timeout=900)
        assert 'MESH RTL PASS' in log
        r=rtl.compare(case,p,w,x,inputs,folder)
        r['peak_window']=validate_window(folder,8,False)
        save(out/f"{case['name']}_rtl.json",r)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['mapper','architecture','rtl'])
    ap.add_argument('checkpoint',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--projection', choices=['k_proj','v_proj'])
    a=ap.parse_args()
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if a.stage=='rtl':
        tb=out/'window.sv'
        tb.write_text(window_testbench(rtl.TB.read_text(),8))
        rtl.command(['iverilog','-g2012','-s','tb_nmc_mesh_system','-o',out/'mesh.vvp',*rtl.SOURCES,tb],out,'compile')
    for label,w,x,golden in workloads(a.checkpoint):
        if a.projection and label != a.projection:
            continue
        if a.stage=='rtl':
            hardware(label,w,x,out)
        else:
            result=(mapping if a.stage=='mapper' else architecture)(w,x,golden)
            save(out/f'{label}_{a.stage}.json',result)


if __name__=='__main__':
    main()
