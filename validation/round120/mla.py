"""Exercise the asymmetric SDPA path on pretrained MLA projections with seeded inputs."""
import gc
from unittest.mock import patch
from contextlib import nullcontext
import json
import os
from pathlib import Path
from statistics import median
import sys

import torch
import torch.nn.functional as F
import metalport
from metalport.sdpa_layout import checked
from validation.round98.routed import prior,prepare

OUT=Path(__file__).resolve().parents[2]/'outputs/round120'


def trial(m,cfg,case):
    cfg.max_seq_len=4097
    m.attn_impl='naive'
    state,norm,_,_=prepare(case,[],None)
    with torch.device('meta'):
        template=m.MLA(cfg).eval()
    weights=prior.decode(state)
    layer=prior.load_block(template,weights.__getitem__,'','mps',torch.float32,
                           zero_buffers=('k_cache','v_cache'))
    time=2049
    x=torch.randn((1,time,7168),device='cpu',generator=torch.Generator().manual_seed(120)).to('mps')
    freq=m.precompute_freqs_cis(cfg)[:time].to('mps')
    x=F.rms_norm(x,(7168,),norm['attn'].float().to('mps'),1e-6)
    q=layer.wq_b(layer.q_norm(layer.wq_a(x[:,-3:]))).view(1,3,128,192)
    q=torch.cat([q[...,:128],m.apply_rotary_emb(q[...,128:],freq[-3:])],dim=-1)
    kv=layer.wkv_a(x)
    pe=m.apply_rotary_emb(kv[...,512:].unsqueeze(2),freq)
    k,v=layer.wkv_b(layer.kv_norm(kv[...,:512])).view(1,time,128,256).chunk(2,dim=-1)
    k=torch.cat([k,pe.expand(-1,-1,128,-1)],dim=-1)
    scale=layer.softmax_scale
    rows=[]
    for dtype in (torch.bfloat16,torch.float16):
        a=q.transpose(1,2).to(dtype)
        b=k.to(dtype).transpose(1,2)
        c=v.transpose(1,2).contiguous().to(dtype)
        assert a.shape==(1,128,3,192) and c.shape==(1,128,time,128)
        mask=torch.ones((3,time),dtype=torch.bool,device='cpu').tril(time-3)
        gold=F.scaled_dot_product_attention(a.cpu().double(),b.cpu().double(),c.cpu().double(),mask,scale=scale)
        bias=mask.to('mps')
        def explicit():
            scores=(a@b.transpose(-1,-2)).float()*scale
            weights=scores.masked_fill(~bias,-torch.inf).softmax(-1).to(dtype)
            return weights@c
        def fused():
            return checked(a,b,c,bias,scale=scale)
        times=[[],[],[]]
        worst=[0.,0.,0.]
        for i in range(8):
            for j in (i%3,(i+1)%3,(i+2)%3):
                with patch('metalport.infer_paged._tile',lambda *args:None) if j==2 else nullcontext():
                    out,t=prior.timed((explicit,fused,fused)[j])
                assert out.is_mps and out.dtype==dtype
                if j:
                    if i==0 and j==1:
                        baseline=out
                    assert torch.equal(out,baseline)
                err=float((out.cpu().double()-gold).norm()/gold.norm())
                assert err<(.04 if not j else .004),err
                worst[j]=max(err,worst[j])
                times[j].append(t)
        rows.append(dict(case=case,exact=True,dtype=str(dtype),scale=scale,keys=time,errors=worst,
                         times=times,median=[median(t[1:]) for t in times]))
        print(case,dtype,rows[-1]['median'],worst,flush=True)
    return rows


@torch.inference_mode()
def main(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    torch.set_num_threads(4)
    with metalport.enable('mps',root=prior.SRC,placement=mode) as ctx:
        m,cfg=prior.upstream()
        rows=[]
        for case in ('v3','r1'):
            rows.extend(trial(m,cfg,case))
            gc.collect()
            torch.mps.empty_cache()
        assert ctx.counts['attention/asymmetric_width']==64
        result=dict(mode=mode,device='mps',fallback='0',rows=rows,calls=dict(ctx.counts))
    (OUT/f'mla-{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(sys.argv[1])
