"""Attention on real first-layer Qwen projections. Sample live tensor allocation separately."""
from pathlib import Path
import os
import sys
import json
import hashlib
from statistics import median
from time import perf_counter

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from safetensors import safe_open
import metalport
from metalport import attention
from metalport.runtime import Unsupported

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/round36'


class Sample(TorchDispatchMode):
    def __init__(self):
        self.start=torch.mps.current_allocated_memory()
        self.high=self.start

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        out=func(*args,**(kwargs or {}))
        self.high=max(self.high,torch.mps.current_allocated_memory())
        return out


def compare(control,candidate,reference):
    times=[[],[]]
    err=[]
    sampled=[]
    sync=torch.mps.synchronize
    for r in range(7):
        for i in (r%2,1-r%2):
            sync()
            start=perf_counter()
            y=(control,candidate)[i]()
            sync()
            if r:
                times[i].append((perf_counter()-start)*1e3)
            assert y.is_mps and y.isfinite().all()
            if not r:
                torch.testing.assert_close(y.cpu(),reference,atol=2e-5,rtol=2e-5)
                err.append((y.cpu()-reference).abs().max().item())
            del y
    for fn in (control,candidate):
        sync()
        with Sample() as s:
            y=fn()
            sync()
        sampled.append(s.high-s.start)
        del y
    return dict(ms=times,median_ms=list(map(median,times)),sampled_live_bytes=sampled,max_abs=err)


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert Path(metalport.__file__).resolve().parent==(ROOT/'.cache/round36/before' if mode=='before' else ROOT)/'metalport'
    report=dict(mode=mode,device='mps',fallback='0')
    path=ROOT/'.cache/ports/qwen/model.safetensors'
    with path.open('rb') as stream:
        report['sha256']=hashlib.file_digest(stream,'sha256').hexdigest()
    assert report['sha256']==json.loads((ROOT/'evidence/round22/results.json').read_bytes())['attention']['flash-qwen-source']['sha256']['model.safetensors']
    g=torch.Generator().manual_seed(108)
    with safe_open(path,framework='pt') as f:
        # First attention projections on synthetic normalized hidden states.
        hidden=torch.randn(4096,896,generator=g)
        def project(letter):
            p='model.layers.0.self_attn.'+letter+'_proj.'
            y=torch.nn.functional.linear(hidden,f.get_tensor(p+'weight').float(),f.get_tensor(p+'bias').float())
            return y.view(4096,-1,64)
        q,k,v=map(project,'qkv')
    with metalport.enable('mps',root=HERE,placement='source' if mode=='before' else mode) as active:
        import backend
        def ids(v):
            return torch.tensor(v,device='mps',dtype=torch.int32)
        def dense(q,k,v,mask=None):
            keys=k.repeat_interleave(7,1)
            vals=v.repeat_interleave(7,1)
            return torch.nn.functional.scaled_dot_product_attention(q.transpose(0,1),
                keys.transpose(0,1),vals.transpose(0,1),attn_mask=mask).transpose(0,1)
        def reference(q,k,v,mask=None):
            return dense(q.double(),k.double(),v.double(),mask).float()
        query=q[:12].view(3,4,14,64)
        newk,newv=[t[-12:].view(3,4,2,64) for t in (k,v)]
        lens=[254,510,1022]
        table=[[4,2,-1,-1,-1],[9,6,7,-1,-1],[1,11,3,8,5]]
        qd,kd,vd=[backend.place(x) for x in (query,newk,newv)]
        kc,vc=[backend.place(x.view(16,256,2,64)) for x in (k,v)]
        t=ids(table)
        lengths=ids(lens)
        angle=torch.randn(1026,32,generator=g)
        cos,sin=backend.place(angle.cos()),backend.place(angle.sin())
        def cache():
            return backend.flash_attn_with_kvcache(qd,kc,vc,kd,vd,cos,sin,lengths,block_table=t,causal=True)
        if mode=='before':
            for key,fn in [('paged',cache),
                ('rotary',lambda:backend.flash_attn_with_kvcache(qd,kc,vc,kd,vd,cos,sin,ids([0,0,0]))),
                ('sparse',lambda:attention.block_sparse_attention)]:
                try:
                    fn()
                except (Unsupported,AttributeError) as exc:
                    report[key]=str(exc)
                else:
                    raise AssertionError(key)
            return report
        def rotate(x,n):
            pairs=x.reshape(4,-1,32,2).double()
            a=angle[n:n+4,None].double()
            return torch.view_as_real(torch.view_as_complex(pairs)*torch.polar(torch.ones_like(a),a)).flatten(-2).float()
        targets=[]
        resident=[]
        for i,n in enumerate(lens):
            p=table[i][:(n+255)//256]
            qr=rotate(query[i],n)
            kr=torch.cat([k.view(16,256,2,64)[p].flatten(0,1)[:n],rotate(newk[i],n)])
            vr=torch.cat([v.view(16,256,2,64)[p].flatten(0,1)[:n],newv[i]])
            mask=torch.arange(n+4)[None]<=n+torch.arange(4)[:,None]
            targets.append(reference(qr,kr,vr,mask))
            resident.append([backend.place(x) for x in (qr,kr,vr,mask)])
        report['paged']=compare(lambda:torch.stack([dense(*args) for args in resident]),cache,torch.stack(targets))
        a,b,c=[backend.place(x[None]) for x in (q[:256],k,v)]
        pairs=[[i,63-i] for i in range(4)]
        ptr=ids([0,2,4,6,8])
        cols=ids(sum(pairs,[]))
        mask=torch.zeros(256,4096,dtype=torch.bool)
        for row,blocks in enumerate(pairs):
            for col in blocks:
                mask[64*row:64*(row+1),64*col:64*(col+1)]=True
        m=backend.place(mask)
        target=reference(q[:256],k,v,mask)[None]
        # Keep the uncentered failure visible. Compare both timed paths with
        # centering enabled, against the original uncentered CPU FP64 reference.
        raw=dense(a[0],b[0],c[0],m)[None].cpu()
        report['uncentered_dense_max_abs']=float((raw-target).abs().max())
        report['sparse']=compare(lambda:dense(a[0],b[0]-b[0].mean(0,keepdim=True),c[0],m)[None],
            lambda:attention.block_sparse_attention(a,b,c,ptr,cols,64),target)
        report['calls']=dict(active.counts)
    return report


if __name__=='__main__':
    mode=sys.argv[1]
    r=run(mode)
    print(mode,r['paged'],r['sparse'])
    (OUT/(mode+'.json')).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
