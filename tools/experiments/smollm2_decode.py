"""Greedy cached decode with layer-0 K/V simulated during incremental steps."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from compiler.grid_mapper import map_grid
from simulator.system.scalable import run_grid
from smollm2_projection import quantize


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('checkpoint_dir',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    tok=AutoTokenizer.from_pretrained(args.checkpoint_dir,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.checkpoint_dir,local_files_only=True,
                                               dtype=torch.float32,attn_implementation='eager').eval()
    plan=map_grid(192,576,grid=(1,32),placement='compact',reduction='tree')
    prompts=['What is the capital of France?', 'Translate the word water into Spanish.',
             'Name one advantage of local processing.']
    results=[]
    for prompt in prompts:
        ids=tok.apply_chat_template([dict(role='user',content=prompt)],add_generation_prompt=True,
                                    tokenize=True,return_tensors='pt')
        traces=[]
        def hook(name):
            def project(module,inputs,original):
                xq,sx=quantize(inputs[0][0,0].numpy())
                wq,sw=weights[name]
                golden=wq @ xq
                sim=run_grid(plan,wq.tolist(),xq.tolist(),input_window=8)
                if sim.done_count!=1 or sim.y!=golden.tolist():
                    raise AssertionError(f'integer mismatch in {name}')
                y=(np.asarray(sim.y,dtype=np.float32)*sw.ravel()*sx).reshape(1,1,-1)
                ref=original.numpy()
                traces.append(dict(name=name,cycles=sim.cycles,
                                   relative_l2=float(np.linalg.norm(y-ref)/np.linalg.norm(ref))))
                return torch.from_numpy(y)
            return project
        attention=model.model.layers[0].self_attn
        weights={name:quantize(getattr(attention,name).weight.numpy(),axis=1)
                 for name in ('k_proj','v_proj')}
        tokens={}
        logits={}
        for mode in ('float','nmc'):
            # Prefill supplies the first output token in both paths.
            # Capture that token from the same prefill that creates the cache.
            # Subsequent forwards consume one generated token per call.
            context=model(ids,use_cache=True)
            cache=context.past_key_values
            token=context.logits[:,-1].argmax(dim=-1,keepdim=True)
            sequence=[int(token.item())]
            scores=[]
            handles=[getattr(attention,n).register_forward_hook(hook(n)) for n in weights] if mode=='nmc' else []
            try:
                for _ in range(24):
                    if sequence[-1]==tok.eos_token_id:
                        break
                    step=model(token,past_key_values=cache,use_cache=True)
                    cache=step.past_key_values
                    scores.append(step.logits[0,-1].clone())
                    token=scores[-1].argmax().reshape(1,1)
                    sequence.append(int(token.item()))
            finally:
                for h in handles:h.remove()
            tokens[mode]=sequence
            logits[mode]=scores
        shared=[]
        for i,(f,n) in enumerate(zip(logits['float'],logits['nmc'])):
            if tokens['float'][:i+1]!=tokens['nmc'][:i+1]:break
            shared.append(dict(top1_match=bool(f.argmax()==n.argmax()),max_abs_logit=float((f-n).abs().max())))
        results.append(dict(prompt=prompt,token_ids=tokens,text={m:tok.decode(s,skip_special_tokens=True)
                            for m,s in tokens.items()},matched_prefix_steps=shared,trace=traces))
        args.out.write_text(json.dumps(results,indent=2)+'\n')
        print(prompt,tokens,flush=True)


if __name__=='__main__':
    main()
