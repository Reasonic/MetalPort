"""A hash-verified public Triton function with and without a test tuning decorator."""
import ast,hashlib,json,os,sys
from pathlib import Path
from statistics import median
from time import perf_counter
import torch
import metalport
from metalport.compat import prepare
from metalport.runtime import Unsupported

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.cache/round98'
OUT=ROOT/'outputs/round98'
TUNE="""@triton.autotune(configs=[
 triton.Config({'BLOCK_SIZE':64},num_warps=2),
 triton.Config({'BLOCK_SIZE':128},num_warps=4),
 triton.Config({'BLOCK_SIZE':256},num_warps=8)],key=['n_elements'])
"""


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    digest=hashlib.sha256((BASE/'add.py').read_bytes()).hexdigest()
    assert digest=='842430949e0ccde4fbce07606cce3ac4bac36bf21b2b12619a31b795ca4029b3'
    raw=(BASE/'add.py').read_text()
    fn=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='add_kernel')
    body=''.join(raw.splitlines(True)[fn.decorator_list[0].lineno-1:fn.end_lineno])
    work=BASE/'vector'
    work.mkdir(exist_ok=True)
    sys.path.insert(0,str(work))
    plain='import triton\nimport triton.language as tl\n'
    for name,src in [('original98',body),('tuned98',TUNE+body)]:
        (work/(name+'.py')).write_text(plain+src)
    review=prepare(work/'tuned98.py')['review_count']
    if mode=='before':
        assert review
        return dict(review=review)
    assert not review
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
        try:
            import tuned98
        except ModuleNotFoundError as e:
            assert e.name=='triton'
            return dict(missing=e.name)
        raise AssertionError('matched execution needed')
    sync=torch.mps.synchronize
    rows=[]
    with metalport.enable('mps',root=work,placement=mode) as ctx:
        start=perf_counter()
        import original98,tuned98
        setup=perf_counter()-start
        for n in [1,63,64,129,255,256,257,4097,1039872,1048579]:
            for offset in (0,3):
                a=torch.arange(n,dtype=torch.float32)%533*.125
                b=a.flip(0)
                x,y=[torch.nn.functional.pad(t,(offset,2)).to('mps')[offset:-2] for t in (a,b)]
                buf=torch.full((n+offset+3,),-33.,device='mps')
                out=buf[offset:-3]
                samples=[[],[],[]]
                def grid(meta):
                    return ((n+meta['BLOCK_SIZE']-1)//meta['BLOCK_SIZE'],)
                for i in range(8):
                    for j in range(3):
                        k=(i+j)%3
                        out.fill_(float('nan'))
                        sync()
                        t=perf_counter()
                        if k==0:
                            torch.add(x,y,out=out)
                        elif k==1:
                            original98.add_kernel[grid](x,y,out,n,BLOCK_SIZE=128)
                        else:
                            tuned98.add_kernel[grid](x,y,out,n)
                        sync()
                        samples[k].append(1000*(perf_counter()-t))
                        assert torch.equal(out.cpu(),a+b)
                        assert (buf[:offset]==-33.).all() and (buf[-3:]==-33.).all()
                rows.append(dict(n=n,offset=offset,exact=True,first=[s[0] for s in samples],
                                 median=[median(s[1:]) for s in samples],warm=[s[1:] for s in samples]))
        for dest,g in [(x,grid),(out,(2,))]:
            try:
                tuned98.add_kernel[g](x,y,dest,n)
            except Unsupported:
                pass
            else:
                raise AssertionError('unproved launch')
        assert torch.equal(out.cpu(),a+b) and torch.equal(x.cpu(),a)
        return dict(mode=mode,device='mps',fallback='0',setup=setup,rows=rows,calls=dict(ctx.counts),sha256=digest)


if __name__=='__main__':
    mode=sys.argv[1]
    r=run(mode)
    print(r.get('calls',r))
    (OUT/f'tune-{mode}.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
