"""Only the shared branch and one selected expert from a real layer."""
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file

from prepare import ROOT, OUT, PARTS, SRC, DIGEST, FILE, REV, names, weights
from metalport.sharding import GatedMLPShard, _read
from metalport.runtime import Unsupported
import metalport
sys.path.insert(1,str(ROOT/'validation/round59'))
from probe import start,open_group


def scales(keys):
    return tuple(k+'_scale_inv' for k in keys)


def reference(state,keys):
    result=[]
    for key in keys:
        scale=state[key+'_scale_inv'].repeat_interleave(128,0).repeat_interleave(128,1)
        result.append(state[key].float()*scale)
    return tuple(result)


def check_router(data,m):
    config=m.ModelArgs(**json.loads((SRC/'configs/config_671B.json').read_bytes()))
    gate=m.Gate(config).float().eval()
    gate.load_state_dict(data,strict=True)
    x=torch.randn((256,config.dim),generator=torch.Generator().manual_seed(108))
    scores=F.linear(x,data['weight'].float()).sigmoid()
    ranked=scores+data['bias']
    groups=ranked.view(256,8,32).topk(2,dim=2).values.sum(-1).topk(4).indices
    keep=torch.zeros(256,8,dtype=torch.bool).scatter_(1,groups,True).repeat_interleave(32,1)
    ids=ranked.masked_fill(~keep,-torch.inf).topk(8).indices
    expected=scores.gather(1,ids)
    expected=expected/expected.sum(-1,keepdim=True)*2.5
    factors,idx=gate.to('mps')(x.to('mps'))
    assert idx.is_mps and factors.is_mps and torch.equal(ids,idx.cpu())
    torch.testing.assert_close(factors.cpu(),expected,atol=1e-6,rtol=1e-5)
    rows,slots=(ids==0).nonzero(as_tuple=True)
    assert 0<len(rows)<len(x)
    return x,rows,expected[rows,slots,None],factors.cpu()[rows,slots,None]


def measure(mode,shards,data):
    sys.path.insert(0,str(SRC))
    import model as m
    assert Path(m.__file__).resolve()==SRC/'model.py'
    x,rows,coeff,weight=check_router(data,m)
    state=load_file(str(FILE))
    inputs=(x,x[rows])
    results=[]
    predicted=[]
    controls=[]
    for j,(part,shard,host) in enumerate(zip(PARTS,shards,inputs)):
        keys=names(part)
        a,b,c=reference(state,keys)
        for local,full in zip(shard.weights,(a[:1024],b[:1024],c[:,:1024])):
            assert local.is_mps
            torch.testing.assert_close(local.cpu(),full,atol=0,rtol=0)
        # Cross-check a misaligned middle partition, including both boundary tiles.
        _,(lo,hi),extra=_read(FILE,keys,1,3,'mps',scale_names=scales(keys))
        for local,full in zip(extra,(a[lo:hi],b[lo:hi],c[:,lo:hi])):
            torch.testing.assert_close(local.cpu(),full,atol=0,rtol=0)
        del extra
        model=(m.MLP if j==0 else m.Expert)(7168,2048).float().eval()
        model.load_state_dict({'w1.weight':a,'w2.weight':c,'w3.weight':b},strict=True)
        model.to('mps')
        assert all(p.is_mps for p in model.parameters())
        ref=F.linear(F.silu(F.linear(host,a))*F.linear(host,b),c)
        src=host.to('mps')
        samples=[[],[]]
        error=[0.,0.]
        for i in range(6):
            for which in (i%2,1-i%2):
                torch.mps.synchronize()
                t=perf_counter()
                out=(model,shard)[which](src)
                torch.mps.synchronize()
                samples[which].append(1000*(perf_counter()-t))
                assert out.is_mps and out.dtype==torch.float32 and out.isfinite().all()
                err=float((out.cpu()-ref).norm()/ref.norm())
                assert err<1e-4,err
                error[which]=max(error[which],err)
                if i==0 and which:
                    predicted.append(out.cpu())
        controls.append(ref)
        results.append(dict(part=part,rows=len(host),relative_l2=error,unaligned=[lo,hi],
                            first_ms=[v[0] for v in samples],warm_ms=[v[1:] for v in samples],
                            median_ms=[median(v[1:]) for v in samples]))
    gold=controls[0].clone()
    gold[rows]+=coeff*controls[1]
    estimate=predicted[0].clone()
    estimate[rows]+=weight*predicted[1]
    delta=float((estimate-gold).norm()/gold.norm())
    assert delta<1e-4
    return dict(router_matches=256*8,partial_relative_l2=delta,selected=rows.tolist(),results=results)


def worker(rank,path,mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    data=weights()
    torch.set_num_threads(2)
    open_group(rank,path,seconds=60)
    target='mps' if rank==0 else 'cpu'
    try:
        with metalport.enable(target,root=SRC,placement=mode) as ctx:
            keys=names(PARTS[0])
            wrong=scales(keys)
            if rank:
                wrong=(wrong[1],wrong[0],wrong[2])
            try:
                GatedMLPShard(FILE,keys,target,scale_names=wrong)
            except Unsupported:
                pass
            else:
                raise AssertionError('Accepted mismatched scale identities')
            t=perf_counter()
            shards=[]
            for part in PARTS:
                keys=names(part)
                shards.append(GatedMLPShard(FILE,keys,target,scale_names=scales(keys)))
            if not rank:
                torch.mps.synchronize()
            record=dict(device=target,rank=rank,load_s=perf_counter()-t,mode=mode,revision=REV,
                        sha256=DIGEST,fallback='0',reject_mismatch=True)
            if rank:
                for shard in shards:
                    for _ in range(6):
                        assert shard().device.type=='cpu'
            else:
                record.update(measure(mode,shards,data))
                print(mode,len(record['selected']),record['partial_relative_l2'],flush=True)
            record['calls']=dict(ctx.counts)
            assert ctx.counts['sharding/gloo_all_reduce']==12
            (OUT/f'{mode}-{rank}.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    start(worker,sys.argv[1])
