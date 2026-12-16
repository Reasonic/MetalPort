"""A plain cpp_extension.load caller with both original source files."""
import hashlib,json,os,sys
from pathlib import Path
from statistics import median
from time import perf_counter
import torch
import metalport
from metalport.runtime import Unsupported

ROOT=Path(__file__).resolve().parents[2]
CALL=Path(__file__).parent/'callers'
sys.path.insert(0,str(CALL))


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    cpp=ROOT/'.cache/round99/muladd.cpp'
    cu=ROOT/'.cache/round98/muladd.cu'
    digests=[hashlib.sha256(p.read_bytes()).hexdigest() for p in (cpp,cu)]
    assert digests==['f242aa3bcf62343fa217355a610eddf1a06fba81fb13ccfa05c0922dd88ad97a',
                     '45fd292b9cdb7afd06b6e94495772e942014de2759414b0dee8a96c129064400']
    if mode=='before':
        with metalport.enable('mps',root=CALL):
            try:
                import registration99
            except Unsupported:
                return dict(rejected=True)
            raise AssertionError('unexpected automatic registration')
    from metalport.aten_binding import resolve_aten,validate_companion
    ns,m=resolve_aten(cu.read_text())
    count=0
    for a,b in [('float c)','int c)'),('Tensor(a!)','Tensor'),(' -> ()',' -> Tensor'),
                ('TORCH_LIBRARY(extension_cpp','TORCH_LIBRARY(other'),('&mymul_cpu','&mymuladd_cpu'),
                ('mymul(Tensor a, Tensor b)','mymul(Tensor a, Tensor a)'),
                ('mymul(Tensor','other(Tensor'),('PyModule_Create','other'),('m.def','m.other')]:
        assert a in cpp.read_text()
        try:
            validate_companion(cpp.read_text().replace(a,b,1),ns,m)
        except Unsupported:
            count+=1
        else:
            raise AssertionError(a)
    sync=torch.mps.synchronize
    rows=[]
    with metalport.enable('mps',root=CALL,placement=mode) as ctx:
        t=perf_counter()
        import registration99
        setup=perf_counter()-t
        assert not hasattr(torch.ops.extension_cpp,'mymul')
        for n in (1,63,255,256,257,8195,1048579):
            for pitch in (1,2):
                a=(torch.arange(n*pitch,dtype=torch.float32)%73-36)/32.
                b=a.roll(2)
                x,y=[v.to('mps')[::pitch] for v in (a,b)]
                a,b=a[::pitch],b[::pitch]
                ref=a*b-.375,a*b,a+b
                dst=torch.full((n+14,),-19.,device='mps')
                out=dst[7:-7]
                samples=[[],[]]
                for i in range(6):
                    for j in (i%2,1-i%2):
                        out.fill_(float('nan'))
                        sync()
                        t=perf_counter()
                        if j:
                            result=registration99.run(x,y,-.375,out)
                        else:
                            result=x*y-.375,x*y,torch.add(x,y,out=out)
                        sync()
                        samples[j].append(1000*(perf_counter()-t))
                        assert all(v.is_mps and torch.equal(v.cpu(),r) for v,r in zip(result,ref))
                        assert (dst[:7]==-19.).all() and (dst[-7:]==-19.).all()
                rows.append(dict(n=n,pitch=pitch,first=[s.pop(0) for s in samples],warm=samples,
                                 median=list(map(median,samples)),exact=True))
        calls=dict(ctx.counts)
    assert not hasattr(torch.ops.extension_cpp,'mymul')
    try:
        registration99.run(x,y,-.375,out)
    except AttributeError:
        pass
    else:
        raise AssertionError('stale registration')
    print(mode,calls)
    return dict(mode=mode,device='mps',fallback='0',rejected=count,sha256=digests,setup=setup,calls=calls,rows=rows)


if __name__=='__main__':
    mode=sys.argv[1]
    (ROOT/f'outputs/round99/paired-{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
