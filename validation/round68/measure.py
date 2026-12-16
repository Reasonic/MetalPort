"""Demand-load real routes, then check them against independent CPU arithmetic."""
import gc
import json
import os
import sys
from statistics import median
from time import perf_counter

import torch
from torch import nn
import torch.nn.functional as F

import metalport
from metalport.diffusion import load_block
from metalport.experts import load_expert_block
from metalport.runtime import Unsupported
import r1
from data import (HERE,ROOT,SRC,REV,attention,decode,expert,headers,inputs,reference,
                  upstream,weights)


OUT=ROOT/'outputs/round68'
SPECS={f'w{i}.weight':(f'w{i}.weight_scale_inv','block',128) for i in (1,2,3)}


def materialize(m,cfg,block,gate,read,state,norm):
    with torch.device('meta'):
        template=(m.Block(3,cfg) if block else m.MoE(cfg)).eval()
    base='ffn.' if block else ''
    fields={base+'gate.'+k:t for k,t in gate.items()}
    fields.update({base+'shared_experts.'+k:t for k,t in read(-1).items()})
    if block:
        fields.update({'attn.'+k:t for k,t in state.items()})
        fields.update({k+'_norm.weight':t for k,t in norm.items()})
    specs={k:(k+'_scale_inv','block',128) for k,v in fields.items() if v.dtype==torch.float8_e4m3fn}
    return load_expert_block(template,fields.__getitem__,'','mps',torch.float32,
                             path=base+'experts',capacity=8,read_expert=read,
                             fp8_specs=specs,expert_specs=SPECS,
                             zero_buffers=('attn.kv_cache','attn.pe_cache') if block else ())


def block_reference(m,cfg,state,norm,gate,read):
    # Retain only the MLA/residual/normalized input from the layer-3 control.
    ref=reference(m,cfg,state,norm)
    z=ref['z']
    ids,coeff=r1.route(z,gate)
    y=torch.zeros_like(z)
    for i in sorted(set(ids.flatten().tolist()))+[-1]:
        w=decode(read(i))
        rows,slots=(ids==i).nonzero(as_tuple=True)
        local=z if i==-1 else z[rows]
        branch=F.linear(F.silu(F.linear(local,w['w1.weight']))*F.linear(local,w['w3.weight']),
                        w['w2.weight'])
        if i==-1:
            y+=branch
        else:
            y[rows]+=branch*coeff[rows,slots,None]
    return dict(output=ref['residual']+y.unsqueeze(0),ids=ids,coeff=coeff)


def eager(m,cfg,block,gate,read,ids,state,norm):
    with torch.device('meta'):
        template=(m.Block(3,cfg) if block else m.MoE(cfg)).eval()
    base='ffn.' if block else ''
    ffn=template.ffn if block else template
    fields={base+'gate.'+k:t for k,t in gate.items()}
    if block:
        fields.update({'attn.'+k:v for k,v in decode(state).items()})
        fields.update({k+'_norm.weight':v for k,v in norm.items()})
    for i in range(cfg.n_routed_experts):
        if i not in ids:
            ffn.experts[i]=None
    previous=None
    current=None
    def get(key):
        nonlocal previous,current
        if key in fields:
            return fields[key]
        part,suffix=key.removeprefix(base).split('.w',1)
        i=-1 if part=='shared_experts' else int(part.split('.')[-1])
        if previous!=i:
            current=decode(read(i))
            previous=i
        return current['w'+suffix]
    return load_block(template,get,'','mps',torch.float32,
                      zero_buffers=('attn.kv_cache','attn.pe_cache') if block else ())


def moe_reference(x,gate,read):
    ids,coeff=r1.route(x,gate)
    y=torch.zeros_like(x)
    for i in sorted(ids[0].tolist())+[-1]:
        w=decode(read(i))
        branch=F.linear(F.silu(F.linear(x,w['w1.weight']))*F.linear(x,w['w3.weight']),w['w2.weight'])
        y+=branch if i==-1 else branch*coeff[ids==i]
    return dict(output=y,ids=ids,coeff=coeff)


def timed(fn):
    torch.mps.synchronize()
    t=perf_counter()
    result=fn()
    torch.mps.synchronize()
    return result,1000*(perf_counter()-t)


def run_case(m,cfg,case,selected=None):
    control=selected is not None
    block=case!="r1_moe"
    gc.collect()
    torch.mps.empty_cache()
    state=norm=None
    if case=='r1':
        state,norm,gate,read=r1.prepare(full=True)
        x=inputs()
    elif block:
        head=headers()
        lock=json.loads((HERE/'ranges.json').read_bytes())
        state,norm=attention(head)
        gate=weights()
        x=inputs()
        read=lambda i: expert(head,i,lock)
    else:
        x,gate,read=r1.prepare()
    requests=[]
    def reader(i):
        requests.append(i)
        return read(i)
    def load():
        if not control:
            return materialize(m,cfg,block,gate,reader,state,norm)
        return eager(m,cfg,block,gate,read,selected,state,norm)
    gpu=x.to('mps')
    if block:
        freq=m.precompute_freqs_cis(cfg)[:3].to('mps')
        mask=torch.full((2,2),-torch.inf,device='mps').triu_(1)
    torch.mps.synchronize()
    initial=torch.mps.current_allocated_memory()
    net,setup=timed(load)
    ffn=net.ffn if block else net
    bank=ffn.experts
    assert len(bank)==256 and all(p.device.type=='mps' for p in net.parameters())
    if not control:
        assert requests==[-1] and not bank.resident
    captures=[]
    hook=ffn.gate.register_forward_hook(lambda mod,args,out: captures.append(out))
    def step():
        return net(gpu[:,2:],2,freq[2:],None) if block else net(gpu)
    if block:
        first,prefill=timed(lambda: net(gpu[:,:2],0,freq[:2],mask))
        prefix=[b[:,:2].clone() for b in net.attn.buffers()]
    last,cold=timed(step)
    hook.remove()
    live=torch.mps.current_allocated_memory()-initial
    saved=requests.copy()
    times=[]
    for _ in range(9):
        out,elapsed=timed(step)
        times.append(elapsed)
        assert torch.equal(last,out)
    if block:
        assert all(torch.equal(a,b[:,:2]) for a,b in zip(prefix,net.attn.buffers()))
        assert len(prefix)==2
    # Compute reference decisions only after the bank has completed all calls.
    if block:
        ref=block_reference(m,cfg,state,norm,gate,read)
    else:
        ref=moe_reference(x,gate,read)
    ids=torch.cat([p[1] for p in captures])
    coeff=torch.cat([p[0] for p in captures])
    assert ids.device.type=='mps' and torch.equal(ids.cpu(),ref['ids'])
    output=torch.cat((first,last),1) if block else last
    def error(result,target):
        assert result.device.type=='mps' and result.shape==target.shape and result.dtype==torch.float32
        rel=((result.cpu()-target).norm()/target.norm()).item()
        assert rel<1e-4,rel
        return rel
    result=dict(setup_ms=setup,cold_last_ms=cold,repeat_ms=times,median_ms=median(times),
                live_delta_bytes=live,ids=ids.tolist(),output_l2=error(output,ref['output']),
                weight_l2=error(coeff,ref['coeff']),repeat_identical=True)
    if block:
        result.update(prefill_ms=prefill,prefix_unchanged=True)
    if control:
        result['expert_bytes']=sum(p.numel()*p.element_size() for p in bank.parameters())
    else:
        assert requests==saved and sorted(bank.resident)==sorted(ids[-1].tolist())
        assert bank.peak==8 and bank.misses==len(saved)-1 and bank.hits>=72
        assert set(saved[1:])==set(ids.flatten().tolist())
        result.update(hits=bank.hits,misses=bank.misses,evictions=bank.evictions,peak=bank.peak,
                      reads=saved[1:],expert_bytes=bank.resident_bytes)
        bank.clear()
        assert not bank.resident and not bank.resident_bytes
        missing=next(i for i in range(1,256) if i not in saved)
        try:
            bank[missing](gpu.reshape(-1,7168)[:1])
        except Unsupported as exc:
            assert isinstance(exc.__cause__,(KeyError,FileNotFoundError)) and not bank.resident
            result['missing_rejected']=True
        else:
            raise AssertionError('absent route was silently substituted')
    return result,output.cpu()


def main(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    torch.set_num_threads(4)
    headers()
    report=dict(mode=mode,device='mps',fallback='0',v3_revision=REV,r1_revision=r1.REV)
    with metalport.enable('mps',root=SRC,placement=mode) as ctx:
        m,cfg=upstream()
        cfg.max_seq_len=4097
        m.attn_impl='absorb'
        for case in ('v3','r1','r1_moe'):
            bounded,first=run_case(m,cfg,case)
            selected=sorted(set(bounded['reads']))
            eager,second=run_case(m,cfg,case,selected)
            assert torch.equal(first,second)
            report[case]=dict(bounded=bounded,host_eager=eager,identical=True)
            print(mode,case,bounded['median_ms'],eager['median_ms'],bounded['output_l2'],flush=True)
        report['calls']=dict(ctx.counts)
    (OUT/f'{mode}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(sys.argv[1])
