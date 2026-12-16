"""Run an upstream DeepSeek-V3 MoE for one input with every active expert loaded."""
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

from measure import OUT, weights, scales, reference, names, open_group, start, SRC, PARTS, FILE
from prepare import BASE, REV
from ranges import EXPERTS
from metalport.sharding import GatedMLPShard
import metalport


# MoE.forward visits active experts in index order, then calls the shared MLP.
ORDER=tuple(f'experts.{i}' for i in sorted(EXPERTS))+('shared_experts',)


def path_for(part):
    return FILE if part in PARTS else BASE/('expert'+part.split('.')[-1]+'.safetensors')


class Split(torch.nn.Module):
    def __init__(self,shard):
        super().__init__()
        self.shard=shard

    def forward(self,x):
        return self.shard(x)


def measure(shards,data):
    sys.path.insert(0,str(SRC))
    import model as m
    assert Path(m.__file__).resolve()==SRC/'model.py' and m.world_size==1
    config=m.ModelArgs(**json.loads((SRC/'configs/config_671B.json').read_bytes()))
    x=torch.randn((256,config.dim),generator=torch.Generator().manual_seed(108))[8:9]
    scores=F.linear(x,data['weight'].float()).sigmoid()
    ranked=scores+data['bias']
    groups=ranked.view(1,8,32).topk(2,dim=2).values.sum(-1).topk(4).indices
    keep=torch.zeros(1,8,dtype=torch.bool).scatter_(1,groups,True).repeat_interleave(32,1)
    ids=ranked.masked_fill(~keep,-torch.inf).topk(8).indices
    assert ids.tolist()==[list(EXPERTS)],ids
    coeff=scores.gather(1,ids)
    coeff=coeff/coeff.sum(-1,keepdim=True)*2.5
    src=x.to('mps')
    with torch.device('meta'):
        native,split=m.MoE(config),m.MoE(config)
    for net in (native,split):
        assert all(p.is_meta for p in net.parameters())
        net.gate=m.Gate(config).float()
        net.gate.load_state_dict(data,strict=True)
        factors,idx=net.gate.to('mps')(src)
        assert idx.is_mps and factors.is_mps and torch.equal(idx.cpu(),ids)
        torch.testing.assert_close(factors.cpu(),coeff,atol=1e-6,rtol=1e-5)
    gold=torch.zeros_like(x)
    for part in ORDER:
        a,b,c=reference(load_file(str(path_for(part))),names(part))
        out=F.linear(F.silu(F.linear(x,a))*F.linear(x,b),c)
        if part=='shared_experts':
            gold+=out
            layer=native.shared_experts
            split.shared_experts=Split(shards[part])
        else:
            i=int(part.split('.')[-1])
            gold+=out*coeff[0,EXPERTS.index(i)]
            layer=native.experts[i]
            split.experts[i]=Split(shards[part])
        layer.load_state_dict({'w1.weight':a.to('mps'),'w2.weight':c.to('mps'),
                               'w3.weight':b.to('mps')},strict=True,assign=True)
        assert all(p.is_mps for p in layer.parameters())
        del a,b,c
    nets=(native.eval(),split.eval())
    samples=[[],[]]
    error=[0.,0.]
    for i in range(6):
        for j in (i%2,1-i%2):
            torch.mps.synchronize()
            t=perf_counter()
            out=nets[j](src)
            torch.mps.synchronize()
            samples[j].append(1000*(perf_counter()-t))
            assert out.is_mps and out.dtype==torch.float32 and out.shape==x.shape
            err=float((out.cpu()-gold).norm()/gold.norm())
            assert err<1e-4,err
            error[j]=max(error[j],err)
    return dict(selected=ids.tolist()[0],relative_l2=error,shape=list(x.shape),
                first_ms=[v[0] for v in samples],warm_ms=[v[1:] for v in samples],
                median_ms=[median(v[1:]) for v in samples])


def worker(rank,path,mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    data=weights()
    torch.set_num_threads(2)
    open_group(rank,path,seconds=90)
    target='mps' if rank==0 else 'cpu'
    try:
        with metalport.enable(target,root=SRC,placement=mode) as ctx, torch.no_grad():
            t=perf_counter()
            shards={}
            for part in ORDER:
                keys=names(part)
                shards[part]=GatedMLPShard(path_for(part),keys,target,scale_names=scales(keys))
            if not rank:
                torch.mps.synchronize()
            record=dict(device=target,rank=rank,load_s=perf_counter()-t,mode=mode,revision=REV,
                        backend=dist.get_backend(),fallback='0')
            if rank:
                for _ in range(6):
                    for part in ORDER:
                        assert shards[part]().device.type=='cpu'
            else:
                record.update(measure(shards,data))
                print(mode,record['relative_l2'],record['median_ms'],flush=True)
            record['calls']=dict(ctx.counts)
            assert ctx.counts['sharding/gloo_all_reduce']==54 and ctx.counts['sharding/gloo_load']==9
            (OUT/f'complete-{mode}-{rank}.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    start(worker,sys.argv[1])
