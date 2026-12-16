"""Complete multimodal source import, two directions and independent phase selection."""
import ast
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
import metalport
from metalport.compat import prepare
from metalport.runtime import Unsupported

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round102'
SRC=ROOT/'.cache/round48/liger/src/liger_kernel/ops/qwen2vl_mrope.py'
sys.path.insert(0,str(SRC.parent))


def reference(x,cos,sin,sections,inverse):
    z=torch.complex(*x.double().chunk(2,-1))
    table=torch.complex(cos.double(),sin.double())
    phase=torch.empty_like(z[:,:1])
    i=0
    for axis,count in enumerate(sections):
        phase[...,i:i+count]=table[axis,:,None,:,i:i+count]
        i+=count
    y=z*(phase.conj() if inverse else phase)
    return torch.cat((y.real,y.imag),-1)


def direct(q,k,cos,sin,sections,inverse):
    def select(x):
        chunks=x[...,:sum(sections)].split(sections,-1)
        return torch.cat([v[i] for i,v in enumerate(chunks)],-1)[:,None]
    c=select(cos)
    s=select(sin)
    def apply(x):
        a,b=x.float().chunk(2,-1)
        parts=(a*c+b*s,b*c-a*s) if inverse else (a*c-b*s,b*c+a*s)
        return torch.cat(parts,-1).to(x.dtype)
    return apply(q),apply(k)


def guards():
    from metalport.pair_plan import section_plan
    src=SRC.read_text()
    def plan(s):
        f=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef))
        return section_plan(f)
    base=plan(src)
    assert base and plan(src.replace('q_tile_1 * cos_row -','q_tile_1 * cos_row +',1))!=base
    count=0
    for old,new in [('pid * (n_qh * hd)','pid * (n_kh * hd)'),('t_end <= cos_offsets','t_end < cos_offsets'),
                    ('mask=t_mask','mask=w_mask'),('h_cos + bs * sl * hd','h_cos + sl * hd'),
                    ('w_sin + cos_offsets','w_cos + cos_offsets'),('q_tile_2 * sin_row','k_tile_2 * sin_row'),
                    ('second_q_mask = first_q_mask','second_q_mask = first_k_mask'),
                    ('tl.arange(0, pad_hd // 2)','tl.arange(0, hd // 2)'),('if not BACKWARD_PASS','if BACKWARD_PASS')]:
        assert old in src
        try:
            assert plan(src.replace(old,new,1)) is None
        except ValueError:
            pass
        count+=1
    return count


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    digest=hashlib.sha256(SRC.read_bytes()).hexdigest()
    assert digest=='5901fdeca8ad4e5b4836cb4a918226203a9fe7be8c309290c4d02d4be16154d3'
    review=prepare(SRC)['review_count']
    if mode=='before':
        assert review
        return dict(review=review)
    assert not review
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
        try:
            import qwen2vl_mrope
        except ModuleNotFoundError as e:
            assert e.name=='triton'
            return dict(missing=e.name)
        raise AssertionError('matched execution needed')
    rejected=guards()
    sync=torch.mps.synchronize
    rows=[]
    gen=torch.Generator().manual_seed(102)
    with metalport.enable('mps',root=SRC.parent,placement=mode) as ctx:
        start=perf_counter()
        import qwen2vl_mrope as api
        assert Path(api.__file__).resolve()==SRC.resolve()
        load=perf_counter()-start
        for i,(b,n,h,g,sections) in enumerate([(1,1,1,1,[0,1,0]),(2,7,3,5,[3,0,4]),
                (1,17,14,2,[8,12,12]),(2,39,7,2,[0,6,23]),(1,257,28,4,[16,24,24]),
                (1,511,16,4,[24,24,16])]):
            d=sum(sections)*2
            phase=torch.randn((3,b,n,d),generator=gen)
            # Intentionally different second halves expose accidental reads.
            cos,sin=phase.cos(),phase.sin()
            c,s=cos.to('mps'),sin.to('mps')
            off=i%2*3
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                src=[torch.randn((b,n,heads,d),generator=gen).to(dtype) for heads in (h,g)]
                dev=[x.to('mps') for x in src]
                stores=[torch.full((x.numel()+2*off,),-11.,device='mps',dtype=dtype) for x in src]
                buffers=[store[off:off+x.numel()].view_as(x).transpose(1,2) for x,store in zip(src,stores)]
                for reverse in (False,True):
                    ref=[reference(x.transpose(1,2),cos,sin,sections,reverse) for x in src]
                    times=[[],[]]
                    for step in range(6):
                        for j in (step%2,1-step%2):
                            for buf,x in zip(buffers,dev):
                                buf.copy_(x.transpose(1,2))
                            sync()
                            t=perf_counter()
                            if not j:
                                actual=direct(*buffers,c,s,sections,reverse)
                            elif reverse:
                                actual=api.qwen2vl_mrope_backward(*buffers,c,s,sections)
                            else:
                                actual=api.LigerQwen2VLMRopeFunction.apply(*buffers,c,s,sections)
                            sync()
                            times[j].append(1000*(perf_counter()-t))
                            assert all(v.is_mps and v.dtype==dtype for v in actual)
                            if j:
                                assert all(v.data_ptr()==x.data_ptr() for v,x in zip(actual,buffers))
                            if step in (0,5):
                                err=max(float((v.cpu().double()-r).norm()/r.norm()) for v,r in zip(actual,ref))
                                assert err<{torch.float32:2e-6,torch.float16:.0006,torch.bfloat16:.005}[dtype],err
                                if j:
                                    error=err
                                if off:
                                    assert all((u[:off]==-11.).all() and (u[-off:]==-11.).all() for u in stores)
                    rows.append(dict(shape=[b,n,h,g,d],offset=off,dtype=str(dtype),sections=sections,
                                     inverse=reverse,l2=error,first=[v.pop(0) for v in times],
                                     warm=times,median=list(map(median,times))))
            assert torch.equal(c.cpu(),cos) and torch.equal(s.cpu(),sin)
        x=torch.ones((1,5,2,32),device='mps').transpose(1,2)
        y=x.clone()
        c=torch.ones((3,1,5,32),device='mps')
        s=c.clone()
        for args in [(x,x,c,s,[2,4,10]),(x,y,c,s,[-1,4,13]),(x,y,c,s,[7,13,0]),
                     (x,y,c.half(),s.half(),[2,3,11]),(x,y,c[:2],s,[2,3,11])]:
            try:
                api.qwen2vl_mrope_forward(*args)
            except Unsupported:
                rejected+=1
                assert (x==1).all() and (y==1).all()
            else:
                raise AssertionError('invalid section launch')
        print(mode,dict(ctx.counts),len(rows))
        return dict(mode=mode,device='mps',fallback='0',sha256=digest,rejected=rejected,setup=load,
                    rows=rows,calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
