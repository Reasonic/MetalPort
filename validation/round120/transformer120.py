"""Run the unmodified upstream Transformer over two native torch.distributed ranks."""
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys

import torch
import torch.distributed as dist
import metalport
from metalport.collectives import staged_gloo,rank_reader
from metalport.runtime import Unsupported
from validation.round98.routed import prior,open_group,start,prepare,KEYS
from validation.round119.live import inventory

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round120'


def generate(net,device):
    tokens=torch.tensor([[95,129,18,177,201],[6,222,138,22,41]],device=device)
    outputs=[]
    for i in range(8):
        logits=net(tokens if not i else tokens[:,-1:],0 if not i else tokens.size(1)-1)
        assert logits.device.type==device
        outputs.append(logits)
        tokens=torch.cat((tokens,logits.argmax(-1,keepdim=True)),dim=1)
    return torch.stack(outputs),tokens[:,5:]


def verify_rejections(rank):
    a=torch.arange(6,device='mps',dtype=torch.float32)
    bad=[lambda:dist.all_reduce(a,async_op=True),
         lambda:dist.all_reduce(a,op=dist.ReduceOp.MAX),
         lambda:dist.all_reduce(a[:5+rank]),
         lambda:dist.all_gather([a,a],a),
         lambda:dist.all_reduce(a) if rank else dist.all_gather([a.clone(),a.clone()],a)]
    for fn in bad:
        try:
            fn()
        except Unsupported:
            assert torch.equal(a.cpu(),torch.arange(6,dtype=torch.float32))
        else:
            raise AssertionError('accepted invalid collective')
    for dtype in (torch.float16,torch.bfloat16,torch.float32):
        x=(a+rank).to(dtype)
        dist.all_reduce(x)
        assert torch.equal(x.cpu().float(),2*a.cpu()+1)
    return len(bad)


def relative(x,y):
    e=float((x.cpu()-y).norm()/y.norm())
    assert e<1e-4,e
    return e


def full(m):
    cfg=m.ModelArgs(dim=256,inter_dim=512,moe_inter_dim=128,n_layers=4,n_dense_layers=1,
        n_heads=4,n_routed_experts=8,n_shared_experts=2,n_activated_experts=2,
        n_expert_groups=2,n_limited_groups=1,score_func='sigmoid',vocab_size=256,q_lora_rank=64,
        kv_lora_rank=64,qk_nope_head_dim=32,qk_rope_head_dim=16,v_head_dim=32,max_seq_len=16,max_batch_size=2)
    torch.manual_seed(120)
    base=m.Transformer(cfg).eval().float()
    for t in base.parameters():
        if t.ndim>1:
            t.normal_(0,.025)
    oracle,ids=generate(base,'cpu')
    assert oracle.isfinite().all()
    return cfg,base,oracle,ids


def micro(m,rank,cfg,base,oracle,ids):
    net=m.Transformer(cfg).eval().float()
    reader=rank_reader(net,base.state_dict().__getitem__,rank,2)
    local={k:reader(k) for k in net.state_dict()}
    net.load_state_dict(local,strict=True)
    net.to('mps')
    assert m.world_size==2 and m.rank==rank
    seen=set()
    for i,layer in enumerate(net.layers[1:]):
        for k,expert in enumerate(layer.ffn.experts):
            if expert is not None:
                expert.register_forward_hook(lambda module,args,out,key=(i,k):seen.add(key))
    ms=[]
    for trial in range(4):
        (v,y),t=prior.timed(lambda:generate(net,'mps'))
        ms.append(t)
        assert torch.equal(y.cpu(),ids),(y,ids)
        error=relative(v,oracle)
        if trial:
            assert torch.equal(last,v)
        last=v
    cache=[relative(getattr(layer.attn,k)[:,:12],getattr(ref.attn,k)[:,:12])
           for layer,ref in zip(net.layers,base.layers) for k in ('kv_cache','pe_cache')]
    assert len(seen)>=6
    return dict(logits_l2=error,cache_l2=cache,tokens=ids.tolist(),seen=sorted(seen),
                weights=sum(t.numel() for t in local.values()),full_parameters=sum(t.numel() for t in base.parameters()),
                times=ms,median=median(ms[1:]),identical=True,synthetic=True)


def real(m,cfg,rank,case,variant):
    cfg.max_seq_len=4097
    state,norm,gate,read=prepare(case,[],None)
    ref=prior.block_reference(m,cfg,state,norm,gate,read)
    with torch.device('meta'):
        template=m.Block(3,cfg).eval()
    ids=inventory(case)
    for i in range(cfg.n_routed_experts):
        if variant=='eager' and i not in ids:
            template.ffn.experts[i]=None
    fields={'ffn.gate.'+k:t for k,t in gate.items()}
    fields.update({'attn.'+k:v for k,v in prior.decode(state).items()})
    fields.update({k+'_norm.weight':v for k,v in norm.items()})
    reads=[]
    current={}
    def reader(key):
        nonlocal current
        if key in fields:
            return fields[key]
        part,suffix=key.removeprefix('ffn.').split('.w',1)
        i=-1 if part=='shared_experts' else int(part.split('.')[-1])
        if not reads or reads[-1]!=i:
            current=prior.decode(read(i))
            reads.append(i)
        return current['w'+suffix]
    get=rank_reader(template,reader,rank,2)
    zeros=('attn.kv_cache','attn.pe_cache')
    if variant=='eager':
        net=prior.load_block(template,get,'','mps',torch.float32,zero_buffers=zeros)
        assert sorted(reads)==[-1]+[i for i in ids if i//128==rank]
    else:
        def demand(i):
            assert i//128==rank
            reads.append(i)
            return read(i)
        local=tuple(range(rank*128,rank*128+128))
        net=prior.load_expert_block(template,get,'','mps',torch.float32,path='ffn.experts',
                capacity=20,read_expert=demand,expert_specs=prior.SPECS,local_indices=local,
                zero_buffers=zeros,packed_swiglu=KEYS if variant=='packed' else None)
        assert reads==[-1]
    x=prior.inputs().to('mps')
    freq=m.precompute_freqs_cis(cfg)[:3].to('mps')
    mask=torch.full((2,2),-torch.inf,device='mps').triu_(1)
    routes=[]
    net.ffn.gate.register_forward_hook(lambda module,args,out:routes.append(out[1]))
    def run():
        first=net(x[:,:2],0,freq[:2],mask)
        last=net(x[:,2:],2,freq[2:],None)
        return torch.cat([first,last],1)
    times=[]
    for j in range(6):
        output,ms=prior.timed(run)
        times.append(ms)
        assert torch.equal(torch.cat(routes[-2:]).cpu(),ref['ids'])
        error=relative(output,ref['output'])
        if j:
            assert torch.equal(previous,output)
        previous=output
    bank=net.ffn.experts
    if variant=='eager':
        expert_bytes=sum(t.nbytes for t in bank.parameters())
    else:
        expert_bytes=bank.resident_bytes
        assert not bank.evictions and len(set(reads))==len(reads) and bank.hits
        assert set(reads)=={-1}|{i for i in ref['ids'].flatten().tolist() if i//128==rank}
    metrics=dict(reads=reads,output_l2=error,times=times,median=median(times[1:]),routes_exact=True,
                 repeat_exact=True,local_heads=net.attn.n_local_heads,expert_bytes=expert_bytes,
                 weight_bytes=sum(t.nbytes for t in net.parameters())+(0 if variant=='eager' else expert_bytes))
    return metrics,output.cpu()


def worker(rank,path,mode):
    torch.set_num_threads(3)
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    info=dict(mode=mode,rank=rank,fallback='0',device='mps',physical_gpus=1,
              model=hashlib.sha256((prior.SRC/'model.py').read_bytes()).hexdigest())
    with torch.inference_mode(),metalport.enable('mps',root=prior.SRC,placement=mode) as ctx:
        m,big=prior.upstream()
        m.attn_impl='absorb'
        config=full(m)
        with torch.inference_mode(False):
            open_group(rank,path,120)
        original=dist.all_reduce,dist.all_gather
        try:
            with staged_gloo():
                info['rejected']=verify_rejections(rank)
                info['micro']=micro(m,rank,*config)
                print(mode,rank,info['micro']['median'],flush=True)
                for case in ('v3','r1'):
                    for variant in ('eager','expanded','packed'):
                        metrics,out=real(m,big,rank,case,variant)
                        if variant=='eager':
                            baseline=out
                        metrics['paired_l2']=relative(out,baseline)
                        info[case if variant=='eager' else case+'-'+variant]=metrics
                        print(mode,rank,case,variant,metrics['median'],metrics['paired_l2'],flush=True)
            assert original==(dist.all_reduce,dist.all_gather)
            info['calls']=dict(ctx.counts)
        finally:
            dist.destroy_process_group()
    (OUT/f'deep-{mode}-{rank}.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    start(worker,sys.argv[1])
