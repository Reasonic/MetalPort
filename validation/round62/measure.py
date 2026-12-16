"""One full upstream DeepSeek-V3 block, two cache layouts, prefill then decode."""
import gc
import json
import os
import sys
from statistics import median
from time import perf_counter

import torch
import torch.nn.functional as F
import metalport
from metalport.diffusion import load_block
from data import (HERE,OUT,SRC,REV,attention,decode,expert,headers,inputs,reference,
                  upstream,weights)


def gold_ffn(ref,head,lock):
    z=ref['z']
    y=torch.zeros_like(z)
    for i in sorted(int(k) for k in lock)+[-1]:
        w=decode(expert(head,i,lock))
        if i==-1:
            local=z
        else:
            rows,slots=(ref['ids']==i).nonzero(as_tuple=True)
            local=z[rows]
        branch=F.linear(F.silu(F.linear(local,w['w1.weight']))*F.linear(local,w['w3.weight']),
                        w['w2.weight'])
        if i==-1:
            y+=branch
        else:
            y[rows]+=branch*ref['coeff'][rows,slots,None]
    ref['ffn']=y.unsqueeze(0)
    ref['output']=ref['ffn']+ref['residual']


def build(m,config,head,lock,state,norm,impl,device,host_decode):
    m.attn_impl=impl
    with torch.device('meta'):
        template=m.Block(3,config).eval()
    # Never allow another input to execute a random or zero-filled expert.
    for i in range(config.n_routed_experts):
        if str(i) not in lock:
            template.ffn.experts[i]=None
    cache=('kv_cache','pe_cache') if impl=='absorb' else ('k_cache','v_cache')
    fields={'attn.'+k:t for k,t in state.items()}
    fields.update({k+'_norm.weight':t for k,t in norm.items()})
    fields.update({'ffn.gate.'+k:t for k,t in weights().items()})
    specs={}
    for key,p in template.state_dict().items():
        if key.startswith(('ffn.experts.','ffn.shared_experts.')) or (
                key in fields and fields[key].dtype==torch.float8_e4m3fn):
            specs[key]=(key+'_scale_inv','block',128)
    assert len(specs)==74
    # Hold one expert's packed tensors at a time while materializing the selected state.
    last=None
    current=None
    def read(key):
        nonlocal last,current
        if key in fields:
            return fields[key]
        prefix,suffix=key.split('.w',1)
        i=-1 if prefix=='ffn.shared_experts' else int(prefix.split('.')[-1])
        if i!=last:
            current=expert(head,i,lock)
            last=i
        return current['w'+suffix]
    if host_decode:
        # Independent unpartitioned control, using ordinary host dequantization.
        full=decode(state)
        fields.update({'attn.'+k:v for k,v in full.items()})
        def host(key):
            if key in fields:
                return fields[key]
            t=read(key)
            scale=read(key+'_scale_inv').repeat_interleave(128,0).repeat_interleave(128,1)
            return t.float()*scale
        block=load_block(template,host,'',device,torch.float32,
                         zero_buffers=['attn.'+k for k in cache])
    else:
        block=load_block(template,read,'',device,torch.float32,fp8_specs=specs,
                         zero_buffers=['attn.'+k for k in cache])
    assert all(p.device.type==device and p.dtype==torch.float32 for p in block.parameters())
    assert all(p.device.type==device and p.count_nonzero().item()==0 for p in block.buffers())
    return block,cache


def measure(m,config,head,lock,state,norm,ref,impl,device,host_decode):
    sync=torch.mps.synchronize if device=='mps' else lambda: None
    sync()
    start=perf_counter()
    net,cache=build(m,config,head,lock,state,norm,impl,device,host_decode)
    sync()
    load=perf_counter()-start
    x=inputs().to(device)
    freq=m.precompute_freqs_cis(config)[:3].to(device)
    mask=torch.full((2,2),-torch.inf,device=device).triu_(1)
    full=torch.full((3,3),-torch.inf,device=device).triu_(1)
    def step(pos,end,causal):
        return net(x[:,pos:end],pos,freq[pos:end],causal)
    errors={}
    def check(name,out,target):
        assert out.device.type==device and out.dtype==torch.float32 and out.shape==target.shape
        delta=float((out.cpu()-target).norm()/target.norm())
        assert delta<1e-4,(name,delta)
        errors[name]=max(errors.get(name,0),delta)
    stamps=[[],[]]
    for _ in range(6):
        for j,args in enumerate(((0,2,mask),(2,3,None))):
            sync()
            start=perf_counter()
            result=step(*args)
            sync()
            stamps[j].append((perf_counter()-start)*1000)
            check(('prefill','decode')[j],result,ref['output'][:,args[0]:args[1]])
    captures={}
    def capture(key):
        def hook(module,args,result):
            captures[key]=result
        return hook
    hooks=[layer.register_forward_hook(capture(name)) for name,layer in
           [('attn',net.attn),('gate',net.ffn.gate),('ffn',net.ffn)]]
    try:
        first=step(0,2,mask)
        before={key:getattr(net.attn,key)[:,:2].clone() for key in cache}
        last=step(2,3,None)
        for key in cache:
            buf=getattr(net.attn,key)
            assert torch.equal(before[key],buf[:,:2])
            assert not buf[:,3:].count_nonzero().item()
            check(key,buf[:,:3],ref[key])
        result=step(0,3,full)
        check('full',result,ref['output'])
        check('cached_vs_full',torch.cat((first,last),dim=1),result.cpu())
        check('attn',captures['attn'],ref['attn'])
        check('ffn',captures['ffn'],ref['ffn'])
        coeff,ids=captures['gate']
        assert ids.device.type==device and torch.equal(ids.cpu(),ref['ids'])
        check('coeff',coeff,ref['coeff'])
    finally:
        for hook in hooks:
            hook.remove()
    return dict(layout=impl,load_s=load,relative_l2=errors,first_ms=[s[0] for s in stamps],
                warm_ms=[s[1:] for s in stamps],median_ms=[median(s[1:]) for s in stamps],
                cache_bytes=sum(b.numel()*b.element_size() for b in net.buffers()),
                unchanged_prefix=True,unused_zero=True)


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    torch.set_num_threads(4)
    head=headers()
    state,norm=attention(head)
    lock=json.loads((HERE/'ranges.json').read_bytes())
    device='cpu' if mode=='cpu' else 'mps'
    with metalport.enable(device,root=SRC,placement='source' if mode in ('cpu','control') else mode) as ctx:
        m,config=upstream()
        config.max_seq_len=4097  # keep extended-context scaling, bound cache allocations
        ref=reference(m,config,state,norm)
        assert set(ref['ids'].flatten().tolist())==set(map(int,lock))
        gold_ffn(ref,head,lock)
        results=[]
        for layout in ('absorb','naive'):
            r=measure(m,config,head,lock,state,norm,ref,layout,device,mode in ('control','cpu'))
            print(mode,layout,r['median_ms'],r['relative_l2'],flush=True)
            results.append(r)
            gc.collect()
            if device=='mps':
                torch.mps.empty_cache()
        record=dict(mode=mode,device=device,fallback='0',revision=REV,ids=ref['ids'].tolist(),
                    results=results,calls=dict(ctx.counts))
        (OUT/f'{mode}.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(sys.argv[1])
