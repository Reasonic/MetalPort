"""Run the upstream layer over resident local and owner-assigned experts with live routing."""
import gc
import json
import os
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter

import torch
import torch.distributed as dist
import metalport
from metalport.runtime import Unsupported
from metalport.expert_parallel import ExpertParallelGroup
import hashlib
from validation.round98.routed import KEYS,SCALES,prior,prepare,open_group,start

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round119'


def inventory(case):
    index=62 if case=='v3' else 68
    fields=json.loads((ROOT/f'validation/round{index}/ranges.json').read_bytes())
    return sorted(map(int,fields) if case=='v3' else
                  (int(k[1:-4]) for k in fields if re.fullmatch(r'e\d+\.bin',k)))


class Slot(torch.nn.Module):
    def __init__(self,group,index):
        super().__init__()
        self.group=group
        self.index=index

    def forward(self,x):
        return self.group(self.index,x)


def rejected(fn):
    try:
        fn()
    except Unsupported:
        return
    raise AssertionError('invalid routed operation accepted')


def trial(rank,case,folder,packed):
    available=inventory(case)
    keys=available+[256]
    files=[folder/f'{case}-{k}.safetensors' for k in available+[-1]]
    device='mps'
    if not rank:
        state,norm,gate,read=prepare(case,available+[-1],folder)
        m,cfg=prior.upstream()
        cfg.max_seq_len=4097
        m.attn_impl='absorb'
        assert cfg.n_routed_experts==256
        ref=prior.block_reference(m,cfg,state,norm,gate,read)
        net,local_setup=prior.timed(lambda:prior.eager(m,cfg,True,gate,read,available,state,norm))
        freq=m.precompute_freqs_cis(cfg)[:3].to('mps')
        mask=torch.full((2,2),-torch.inf,device='mps').triu_(1)
        x=prior.inputs().to('mps')
        routes=[]
        hook=net.ffn.gate.register_forward_hook(lambda mod,args,out:routes.append(out[1]))

        def step():
            first=net(x[:,:2],0,freq[:2],mask)
            last=net(x[:,2:],2,freq[2:],None)
            return torch.cat([first,last],1)

        def verify(out):
            assert out.is_mps and torch.equal(torch.cat(routes[-2:]).cpu(),ref['ids'])
            err=float((out.cpu()-ref['output']).norm()/ref['output'].norm())
            assert err<1e-4,err
            return err

        local=[]
        for i in range(5):
            baseline,elapsed=prior.timed(step)
            verify(baseline)
            local.append(elapsed)
        local_bytes=sum(t.nbytes for module in (net.ffn.experts,net.ffn.shared_experts)
                        for t in module.parameters())
        caches=[b[:,:3].clone() for b in net.attn.buffers()]
        assert len(caches)==2
        net.ffn.experts=torch.nn.ModuleList()
        net.ffn.shared_experts=None
        gc.collect()
        torch.mps.empty_cache()
        print(case,'resident baseline',len(keys),median(local[1:]),flush=True)
    dist.barrier()
    owners={}
    for i,(key,file) in enumerate(zip(keys,files)):
        with file.open('rb') as fp:
            owners[key]=(i%2,hashlib.file_digest(fp,'sha256').hexdigest())
    paths={k:p for k,p in zip(keys,files) if owners[k][0]==rank}
    def load(table,local):
        return ExpertParallelGroup(table,local,KEYS,7168,device,scale_names=SCALES,packed=packed)
    # Force an invalid digest before loading any owned weights on either rank.
    wrong={k:(r,'0'*64) for k,(r,_) in owners.items()}
    rejected(lambda:load(wrong,paths))
    rejected(lambda:load(owners,{}))
    dist.barrier()
    t=perf_counter()
    router=load(owners,paths)
    if not rank:
        torch.mps.synchronize()
    dist.barrier()
    setup=perf_counter()-t
    assert all((part.weights is not None)==(k in paths) for k,part in router._parts.items())
    total=sum((part.weights.nbytes if packed else sum(t.nbytes for t in part.weights))
              for part in router._parts.values() if part.weights is not None)
    rejected(lambda:router.run(lambda:None))
    rejected(lambda:router.run(None if rank else lambda:router(299,None)))
    rejected(lambda:router.run(None if rank else lambda:router(keys[1],None)))
    assert router.run(None if rank else lambda:None) is None
    if not rank:
        net.ffn.experts=torch.nn.ModuleList([Slot(router,i) for i in range(256)])
        net.ffn.shared_experts=Slot(router,256)
        slots=[]
        # A separate hook observes the actual selections. It never feeds the worker.
        def observe(mod,args):
            slots.append((mod.index,len(args[0])))
        hooks=[mod.register_forward_pre_hook(observe) for mod in list(net.ffn.experts)+[net.ffn.shared_experts]]
        split=[]
        for i in range(5):
            value,elapsed=prior.timed(lambda:router.run(step))
            err=verify(value)
            assert all(torch.equal(v,b[:,:3]) for v,b in zip(caches,net.attn.buffers()))
            if i:
                assert torch.equal(value,previous)
            previous=value
            split.append(elapsed)
        diff=float((baseline-value).norm()/baseline.norm())
        assert diff<1e-4 and len(slots)==26*5
        assert all(slots[i:i+26]==slots[:26] for i in range(0,len(slots),26))
        assert len(routes)==20 and len(set(k for k,n in slots))==23
        assert [n for k,n in slots[:26] if k==256]==[2,1]
        hook.remove()
        for h in hooks:
            h.remove()
        data=dict(local_bytes=local_bytes,local_setup_ms=local_setup,slots=slots[:26],local_ms=local,split_ms=split,
                  median_ms=[median(local[1:]),median(split[1:])],cpu_l2=err,local_l2=diff,
                  routes_exact=True,cache_exact=True,repeat_exact=True)
        print(case,data['median_ms'],err,diff,flush=True)
    else:
        for _ in range(5):
            assert router.run() is None
        data={}
    return dict(**data,owned_bytes=total,setup_s=setup,table_size=len(owners),local_keys=sorted(paths),rejected=5)


def worker(rank,path,mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    torch.set_num_threads(3)
    open_group(rank,path,120)
    info=dict(physical_gpus=1,rank=rank,device='mps',mode=mode,fallback='0')
    try:
        with metalport.enable(info['device'],root=prior.SRC,placement=mode) as ctx:
            for case,packed in [('v3',False),('v3',True),('r1',True),('r1',False)]:
                tag=case+('-packed' if packed else '-expanded')
                info[tag]=trial(rank,case,Path(path).parent,packed)
                gc.collect()
                torch.mps.empty_cache()
                dist.barrier()
            info['calls']=dict(ctx.counts)
    finally:
        dist.destroy_process_group()
    (OUT/f'experts-{mode}-{rank}.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    start(worker,sys.argv[1])
