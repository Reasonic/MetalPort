"""Compare batched segmented masks with isolated requests and reconstructed dense attention."""
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

if __name__=='__main__' and sys.argv[1] in ('mpsify','TorchDevice'):
    from validation.round41.segment import competitor
    competitor(sys.argv[1])

import numpy as np
import torch
import metalport
from metalport.compat import prepare

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round114'
HERE=Path(__file__).resolve().parent/'callers'
sys.path.insert(0,str(HERE))


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    if mode=='before':
        assert Path(metalport.__file__).resolve().parent==ROOT/'.cache/round114/before/metalport'
        from metalport import infer_attention
        from metalport.runtime import Unsupported
        assert not hasattr(infer_attention,'segment_packbits')
        with metalport.enable('mps'):
            try:
                infer_attention.BatchPrefillWithPagedKVCacheWrapper(torch.empty(64,device='mps'),batch_invariant=True)
            except Unsupported:
                return dict(no_packer=True,rejected=True)
        raise AssertionError('expected a rejection')
    assert not prepare(HERE/'pre114.py')['review_count']
    if mode in ('mpsify','TorchDevice'):
        try:
            import pre114
        except ModuleNotFoundError as e:
            assert e.name=='flashinfer'
            return dict(missing=e.name)
        raise AssertionError('matched run needed')
    from validation.round104.measure import case
    from validation.round111.measure import reference
    from metalport.infer_attention import packbits
    sync=torch.mps.synchronize
    rows=[]
    gen=torch.Generator().manual_seed(114)
    dtype=torch.bfloat16
    with metalport.enable('mps',root=HERE,placement=mode) as ctx:
        t=perf_counter()
        import pre114
        sync()
        setup=perf_counter()-t
        for size,lengths,counts,h,g,d in [
                (1,[1,2,17],[1,2,14],4,1,32),
                (8,[3,9,127,66],[3,5,15,8],6,2,64),
                (16,[16,17,514],[23,5,17],14,2,64),
                (16,[219,2049,4096],[18,7,6],8,2,128),
                (8,[37,19],[11,1],6,3,80)]:
            masks=[]
            for length,count in zip(lengths,counts):
                allowed=torch.rand(count,length,generator=gen)>.42
                allowed[:,-1]=True
                if count>1:
                    allowed[0]=False
                masks.append(allowed)
            flat=torch.cat([t.flatten() for t in masks]).to('mps')
            gpu_masks=[t.to('mps') for t in masks]
            edges=torch.tensor(np.cumsum([0]+[m.numel() for m in masks]),device='mps',dtype=torch.int32)
            expected=[np.packbits(m.numpy(),bitorder='little') for m in masks]
            offsets=np.cumsum([0]+list(map(len,expected))).tolist()
            packing=[[],[]]
            for step in range(6):
                for j in (step%2,1-step%2):
                    sync()
                    t=perf_counter()
                    if j:
                        data,ptr=pre114.pack(flat,edges,'little')
                    else:
                        pieces=[packbits(m.flatten(),'little') for m in gpu_masks]
                        data=torch.cat(pieces)
                        ptr=torch.tensor(np.cumsum([0]+list(map(len,pieces))),device='mps',dtype=torch.int32)
                    sync()
                    packing[j].append(1000*(perf_counter()-t))
                    assert data.is_mps and ptr.is_mps and ptr.dtype==torch.int32 and ptr.tolist()==offsets
                    np.testing.assert_array_equal(data.cpu().numpy(),np.concatenate(expected))
            _,k,v,meta,locations=case(gen,size,lengths,h,g,d,dtype)
            q=torch.randn((sum(counts),h,d),generator=gen).to(dtype)
            meta.insert(0,torch.tensor([0,*counts]).cumsum(0,dtype=torch.int32))
            gold=reference(q,k,v,locations,h,g,masks,0.,torch.float64,counts)
            x,a,b=[t.to('mps') for t in (q,k,v)]
            loc=[idx.to('mps') for idx in locations]
            for layout in ('NHD','HND'):
                tensors=(a,b) if layout=='NHD' else tuple(t.transpose(1,2).contiguous() for t in (a,b))
                op=pre114.create(layout)
                for packed in (True,False):
                    cache=torch.stack(tensors,1) if packed else tensors
                    m=[t.to('mps') if packed else t.clone() for t in meta]
                    mask=data.clone()
                    sync()
                    t=perf_counter()
                    op.plan(*m,h,g,d,size,causal=packed,custom_mask=~flat,
                            q_data_type=dtype,packed_custom_mask=mask)
                    sync()
                    plan=1000*(perf_counter()-t)
                    mask.zero_()
                    for vec in m:
                        vec.fill_(-1)
                    times=[[],[]]
                    for step in range(5):
                        for j in (step%2,1-step%2):
                            sync()
                            t=perf_counter()
                            if j:
                                y,l=op.run_return_lse(x,cache)
                                result,state=y,l
                            else:
                                y,l=reference(x,a,b,loc,h,g,gpu_masks,0.,torch.float32,counts)
                            sync()
                            times[j].append(1000*(perf_counter()-t))
                            assert y.is_mps and l.is_mps and l.dtype==torch.float32
                            err=float((y.cpu().double()-gold[0]).norm()/gold[0].norm())
                            assert err<.004,err
                            torch.testing.assert_close(l.cpu().double(),gold[1],atol=.0001,rtol=1e-5)
                            if j:
                                assert y.dtype==dtype
                                error=err
                    # Compare each request on its own, with the original boolean
                    # mask and no other requests in the plan. Check raw bits.
                    qp,pp,ids,tail=meta
                    for i,n in enumerate(counts):
                        head=int(qp[i])
                        sub=ids[int(pp[i]):int(pp[i+1])]
                        vectors=[torch.tensor([0,v],device='cpu',dtype=torch.int32) for v in (n,len(sub))]
                        op.plan(*vectors,sub,tail[i:i+1],h,g,d,size,q_data_type=dtype,
                                custom_mask=gpu_masks[i].flatten())
                        single,log=op.run_return_lse(x[head:head+n],cache)
                        for part,batch in ((single,result),(log,state)):
                            assert torch.equal(part.cpu().view(torch.uint8),batch[head:head+n].cpu().view(torch.uint8))
                    rows.append(dict(counts=counts,size=size,lengths=lengths,h=h,g=g,d=d,layout=layout,
                                     packed=packed,exact_isolated=True,l2=error,plan_ms=plan,first=[s.pop(0) for s in times],
                                     warm=times,median=list(map(median,times)),offsets=offsets,packing=packing))
        print(mode,len(rows),dict(ctx.counts))
        return dict(mode=mode,device='mps',fallback='0',setup=setup,calls=dict(ctx.counts),rows=rows)


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
