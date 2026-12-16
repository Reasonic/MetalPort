import hashlib,json,os,sys
from pathlib import Path
from statistics import median
from time import perf_counter
import torch
import metalport
from metalport.runtime import Unsupported
from metalport.compat import prepare

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round98'
SRC=ROOT/'.cache/round98/muladd.cu'
CALL=Path(__file__).parent/'callers'
sys.path.insert(0,str(CALL))


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    digest=hashlib.sha256(SRC.read_bytes()).hexdigest()
    assert digest=='45fd292b9cdb7afd06b6e94495772e942014de2759414b0dee8a96c129064400'
    assert not hasattr(torch.ops.extension_cpp,'mymul')
    if mode=='before':
        assert not hasattr(metalport.enable('cpu'),'load_aten')
        metalport.disable()
        return dict(raw_review=prepare(CALL/'raw98.py')['review_count'],aten=False)
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
        import aten98
        missing=[]
        try:
            import raw98
        except ModuleNotFoundError as e:
            assert e.name=='cupy'
            missing.append(e.name)
        try:
            x=torch.ones(5,device='mps')
            aten98.run(x,x,.25,x.clone())
        except AttributeError as e:
            assert 'mymuladd' in str(e)
            missing.append('unregistered_op')
        assert len(missing)==2
        return dict(missing=missing)
    from metalport.aten_binding import resolve_aten
    source=SRC.read_text()
    rejected=0
    for a,b in [('idx < numel','idx <= numel'),('a_ptr, b_ptr','a_ptr, a_ptr'),
                ('m.impl("mymul",','m.impl("mymuladd",'),('0, stream','0, 0'),
                ('a.contiguous()','b.contiguous()'),('at::kFloat','at::kHalf'),
                ('a[idx]','a[idx+1]'),('CUDA, m','CPU, m'),('return result;','return b;')]:
        assert a in source
        try:
            resolve_aten(source.replace(a,b,1))
        except Unsupported:
            rejected+=1
        else:
            raise AssertionError(a)
    rows=[]
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=CALL,placement=mode) as ctx:
        start=perf_counter()
        ctx.load_aten(SRC)
        import aten98,raw98
        setup=perf_counter()-start
        assert not hasattr(torch.ops.extension_cpp,'mymul')
        for n in (1,255,256,257,7131,1048579):
            for strided in (False,True):
                a=(torch.arange(n*2,dtype=torch.float32)%67-33)/16
                b=a.roll(5)
                step=2 if strided else 1
                a,b=[v[:n*step:step] for v in (a,b)]
                x,y=[torch.stack((v,v),1).to('mps')[:,0] if strided else v.to('mps') for v in (a,b)]
                dst=torch.full((n+6,),-89.,device='mps')
                out=dst[3:-3]
                gold=(a*b+.125,a*b,a+b)
                samples=[[],[],[],[]] if not strided else [[],[]]
                for i in range(6):
                    for j in range(len(samples)):
                        k=(i+j)%len(samples)
                        out.fill_(float('nan'))
                        sync()
                        t=perf_counter()
                        if k==0:
                            r=x*y+.125,x*y,torch.add(x,y,out=out)
                        elif k==1:
                            r=aten98.run(x,y,.125,out)
                        elif k==2:
                            out.copy_(x*y+.125)
                            r=(out,)
                        else:
                            stream=raw98.run(x,y,.125,out)
                            assert stream is ctx.default_queue()
                            r=(out,)
                        sync()
                        samples[k].append(1000*(perf_counter()-t))
                        assert all(t.is_mps and torch.equal(t.cpu(),v) for t,v in zip(r,gold))
                        assert (dst[:3]==-89.).all() and (dst[-3:]==-89.).all()
                rows.append(dict(n=n,strided=strided,exact=True,first=[s[0] for s in samples],
                                 median=[median(s[1:]) for s in samples],warm=[s[1:] for s in samples]))
        x=torch.ones(13,device='mps')
        for bad in (x,x[::2],x.half(),x.cpu()):
            try:
                aten98.run(x,x,.125,bad)
            except Unsupported:
                rejected+=1
            else:
                raise AssertionError('unsafe destination')
        assert (x==1).all()
        counts=dict(ctx.counts)
    assert not hasattr(torch.ops.extension_cpp,'mymul')
    return dict(mode=mode,sha256=digest,setup=setup,device='mps',fallback='0',rejected=rejected,rows=rows,calls=counts)


if __name__=='__main__':
    mode=sys.argv[1]
    result=run(mode)
    print(mode,result.get('calls',result))
    (OUT/f'extension-{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
