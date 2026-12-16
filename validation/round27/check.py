"""Offline model probes with explicit storage conversion and paired autocast controls."""
from pathlib import Path
import json
import hashlib
import os
import sys
from statistics import median
from time import perf_counter

import torch
import torch.nn.functional as F
from safetensors.torch import save_file,load_file
from transformers import AutoModel,AutoModelForCausalLM,AutoTokenizer
import metalport
from metalport import fp8
from metalport.runtime import Unsupported

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/round27'
CACHE=ROOT/'.cache/round27'
PROMPTS=['A red sailboat passes a lighthouse in the rain.',
         'Explain why a compass needle points north in a single sentence.',
         'In a library of 128 books, 37 are checked out. How many books remain?']


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def metrics(out,ref,lm):
    out,ref=out.float(),ref.float()
    assert out.shape==ref.shape and out.isfinite().all() and ref.isfinite().all()
    diff=out-ref
    row=dict(relative_l2=(diff.norm()/ref.norm()).item(),max_abs=diff.abs().max().item())
    if lm:
        row.update(same_top1=int((out.argmax(-1)==ref.argmax(-1)).sum()),
                   positions=ref.shape[1],same_next=bool(out[0,-1].argmax()==ref[0,-1].argmax()))
    else:
        row['embedding_cosine']=F.cosine_similarity(out.mean(1),ref.mean(1)).item()
    return row


def timed(actions):
    sync=torch.mps.synchronize
    times=[[] for _ in actions]
    initial=[]
    for i in range(7):
        order=range(len(actions)) if i%2==0 else reversed(range(len(actions)))
        for j in order:
            sync()
            start=perf_counter()
            y=actions[j]()
            sync()
            elapsed=(perf_counter()-start)*1000
            assert y.is_mps and y.isfinite().all()
            if not i:
                initial.append(y)
            else:
                times[j].append(elapsed)
                torch.testing.assert_close(y,initial[j],rtol=0,atol=0)
    return initial,dict(ms=times,median_ms=list(map(median,times)))


def probe(name,mode,kind):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    base=ROOT/'.cache/ports'/name
    lock=json.loads((ROOT/'evidence/round22/results.json').read_bytes())['attention'][f'flash-{name}-source']['sha256']
    assert all(sha(base/k)==v for k,v in lock.items())
    lm=name=='qwen'
    cls=AutoModelForCausalLM if lm else AutoModel
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    model=cls.from_pretrained(base,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa').eval()
    model.config.use_cache=False
    params=dict(model.named_parameters())
    inputs=[tok(prompt,return_tensors='pt').input_ids.to('mps') for prompt in PROMPTS]
    report=dict(name=name,mode=mode,kind=kind,device='mps',fallback='0',torch=torch.__version__,sha256=lock,rows=[])
    if kind=='fp8':
        # Every query projection, not a change to the original checkpoint.
        keys=[k for k in params if k.endswith('q_proj.weight' if lm else 'query.weight')]
        assert len(keys)==(24 if lm else 6)
        data,specs={},{}
        for k in keys:
            x=params[k].detach().clone()
            s=x.abs().amax(1,keepdim=True).clamp_min(1e-8)/57344.
            data[k]=(x/s).to(torch.float8_e5m2)
            data[k+'.scale']=s
            specs[k]=(k+'.scale','row',128)
        dest=CACHE/(name+'-rows.safetensors')
        if not dest.exists():
            save_file(data,dest)
        report.update(derived_sha256=sha(dest),derived_bytes=dest.stat().st_size,matrices=len(keys))
    model.to('mps')
    assert all(p.is_mps for p in model.parameters())
    params=dict(model.named_parameters())
    with metalport.enable('mps',root=HERE,placement=mode) as active:
        import backend
        if kind=='fp8':
            start=perf_counter()
            saved=load_file(dest)
            for k,v in saved.items():
                assert torch.equal(v.view(torch.uint8),data[k].view(torch.uint8))
            decoded=fp8.load_scaled_weights(saved,specs,device='mps')
            torch.mps.synchronize()
            report['load_and_decode_s']=perf_counter()-start
            assert all(torch.equal(decoded[k].cpu(),data[k].float()*data[k+'.scale']) for k in keys)
            report['exact_decoded_weights']=True
            orig={k:params[k].data for k in keys}
        for tokens in inputs:
            if kind=='fp8':
                def call(bank):
                    for k in keys:
                        params[k].data=bank[k]
                    return backend.call(model,tokens,False)
                controls=[lambda:call(orig),lambda:call(decoded)]
            else:
                def native():
                    with torch.autocast('mps',dtype=torch.bfloat16):
                        return model(input_ids=tokens,return_dict=False)[0]
                controls=[lambda:backend.call(model,tokens,False),native,lambda:backend.call(model,tokens,True)]
                seen={}
                def hook(mod,inp,out):
                    assert inp[0].is_mps and out.is_mps
                    k=type(mod).__name__+'/'+str(out.dtype)
                    seen[k]=seen.get(k,0)+1
                handles=[m.register_forward_hook(hook) for m in model.modules() if isinstance(m,(torch.nn.Linear,torch.nn.LayerNorm))]
                backend.call(model,tokens,True)
                for h in handles:
                    h.remove()
                assert seen.get('Linear/torch.bfloat16',0)>0,seen
                report['autocast_observed']=seen
            initial,row=timed(controls)
            row['vs_fp32']=metrics(initial[-1],initial[0],lm)
            if kind=='bf16':
                assert torch.equal(initial[1],initial[2])
                row['exact_vs_native_bf16']=True
            report['rows'].append(row)
            print(name,mode,kind,row['median_ms'],row['vs_fp32'],flush=True)
        report['calls']=dict(active.counts)
        if kind=='fp8':
            assert active.counts['e5m2.unpack/metal']==len(keys)
    return report


if __name__=='__main__':
    name,mode,kind=sys.argv[1:]
    (OUT/f'{kind}-{name}-{mode}.json').write_text(json.dumps(probe(name,mode,kind),indent=2,allow_nan=False)+'\n')
