"""Re-run the upstream cached third-layer-index block with all decode experts split."""
import json,os,sys,tempfile,gc
from pathlib import Path
from time import perf_counter
from statistics import median
import torch
import torch.distributed as dist
from safetensors.torch import save_file
import metalport
from metalport.sharding import GatedMLPShard
from metalport.runtime import Unsupported

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(1,str(ROOT/'validation/round68'))
import measure as prior
from validation.round95.probe import open_group,start
OUT=ROOT/'outputs/round98'
KEYS=('w1.weight','w3.weight','w2.weight')
SCALES=tuple(k+'_scale_inv' for k in KEYS)


class Part(torch.nn.Module):
    def __init__(self,part):
        super().__init__()
        self.part=part

    def forward(self,x):
        return self.part(x)


def prepare(case,ids,folder):
    if case=='v3':
        head=prior.headers()
        lock=json.loads((prior.HERE/'ranges.json').read_bytes())
        state,norm=prior.attention(head)
        gate=prior.weights()
        read=lambda i: prior.expert(head,i,lock)
    else:
        state,norm,gate,read=prior.r1.prepare(full=True)
    for index in ids:
        save_file(read(index),str(folder/f'{case}-{index}.safetensors'))
    return state,norm,gate,read


def trial(rank,case,mode,folder):
    ids=sorted(json.loads((ROOT/'evidence/round68/results.json').read_bytes())[mode][case]['bounded']['ids'][-1])+[-1]
    assert len(set(ids))==len(ids)==9
    files=[folder/f'{case}-{i}.safetensors' for i in ids]
    device='cpu' if rank else 'mps'
    if not rank:
        state,norm,gate,read=prepare(case,ids,folder)
        m,cfg=prior.upstream()
        cfg.max_seq_len=4097
        m.attn_impl='absorb'
        net=prior.materialize(m,cfg,True,gate,read,state,norm)
        freq=m.precompute_freqs_cis(cfg)[:3].to('mps')
        mask=torch.full((2,2),-torch.inf,device='mps').triu_(1)
        x=prior.inputs().to('mps')
        first=net(x[:,:2],0,freq[:2],mask)
        prefix=[b[:,:2].clone() for b in net.attn.buffers()]
        routes=[]
        def step():
            return net(x[:,2:],2,freq[2:],None)
        hook=net.ffn.gate.register_forward_hook(lambda mod,args,out: routes.append(out[1]))
        local=step()
        assert sorted(routes[-1].tolist()[0])==ids[:-1]
        samples=[prior.timed(step)[1] for _ in range(4)]
        reference=prior.block_reference(m,cfg,state,norm,gate,read)['output']
        net.ffn.experts.clear()
    dist.barrier()
    def load(paths,scales):
        return GatedMLPShard.load_many(paths,[KEYS]*len(paths),device,scale_layers=scales)
    for paths,scales in [(files[:2] if rank else files[:2][::-1],[SCALES]*2),
                         (files[:1],[SCALES if rank else SCALES[::-1]])]:
        try:
            load(paths,scales)
        except Unsupported:
            pass
        else:
            raise AssertionError('mismatched shards accepted')
    dist.barrier()
    t=perf_counter()
    parts=load(files,[SCALES]*9)
    if not rank:
        torch.mps.synchronize()
    dist.barrier()
    setup=perf_counter()-t
    assert all(p.interval==(1024*rank,1024*(rank+1)) and p.device.type==device for p in parts)
    if rank:
        for _ in range(5):
            for p in parts:
                p()
        return dict(setup_s=setup)
    modules=torch.nn.ModuleList([None]*cfg.n_routed_experts)
    for index,part in zip(ids[:-1],parts[:-1]):
        modules[index]=Part(part)
    net.ffn.experts=modules
    net.ffn.shared_experts=Part(parts[-1])
    runs=[prior.timed(step) for _ in range(5)]
    hook.remove()
    assert len(routes)==10 and all(torch.equal(r,routes[0]) for r in routes)
    assert len(prefix)==2 and all(torch.equal(a,b[:,:2]) for a,b in zip(prefix,net.attn.buffers()))
    result=runs[0][0]
    assert result.is_mps and all(torch.equal(y,result) for y,_ in runs)
    full=torch.cat([first,result],1).cpu()
    err=float((full-reference).norm()/reference.norm())
    rel=float((result-local).norm()/local.norm())
    assert err<1e-4 and rel<1e-4,(err,rel)
    times=[v for _,v in runs]
    return dict(setup_s=setup,ids=ids,local_ms=samples,split_ms=times[1:],first_ms=times[0],
                median_ms=[median(samples),median(times[1:])],cpu_l2=err,local_l2=rel,
                prefix_exact=True,routes_exact=True,rejected=2)


def worker(rank,path,mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    torch.set_num_threads(3)
    open_group(rank,path,90)
    report=dict(rank=rank,mode=mode,device='cpu' if rank else 'mps',fallback='0')
    try:
        with metalport.enable(report['device'],root=prior.SRC,placement=mode) as ctx:
            for case in ('v3','r1'):
                report[case]=trial(rank,case,mode,Path(path).parent)
                gc.collect()
                if not rank:
                    torch.mps.empty_cache()
                    print(case,report[case],flush=True)
                dist.barrier()
            report['calls']=dict(ctx.counts)
    finally:
        dist.destroy_process_group()
    (OUT/f'deep-{mode}-{rank}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    start(worker,sys.argv[1])
