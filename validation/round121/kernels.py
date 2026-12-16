"""Exercise independent CUDA translation units, dynamic control flow and memory faults."""
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from metalport.compiler import cuda
from metalport.runtime import Unsupported

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).parent/'callers'
OUT=ROOT/'outputs/round121'
CASES={'reduce':'energy','lookup':'lookup','mirror':'mirror','prefix':'prefix','volume':'rearrange','state':'state'}


def kernels():
    for file,name in CASES.items():
        yield name,(HERE/(file+'.cu')).read_text()


def rejected(f,why):
    try:
        f()
    except Unsupported as e:
        assert why in str(e),str(e)
        return
    raise AssertionError(why)


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    gen=torch.Generator().manual_seed(121)
    rows={}
    for name,code in kernels():
        start=perf_counter()
        k=cuda(code,name)
        k.compile()
        cold=1000*(perf_counter()-start)
        trials=[]
        for n in (1,17,385):
            x=torch.randn(n,128,generator=gen)
            if name=='state':
                src=torch.randint(2**31-1,(n,128),dtype=torch.int32,generator=gen)
                a=src.flatten().long()
                i=torch.arange(a.numel())
                b=i.clone()
                for t in range(25):
                    key=(a^t)&7
                    new=a+i
                    for choice,v in enumerate((a+3*b,b,a>>3,a^(t*17),(a<<4)+b)):
                        new[key==choice]=v[key==choice]
                    a,b=new&0xffffffff,a
                ref=(a&0x7fffffff).int()
                initial,tail=[src],[src.numel(),25]
                grid,block=(n,),(128,)
            elif name=='energy':
                x[0,3]=4.
                ref=torch.where((x>=0)&((x>3).cumsum(1)==0),((x+1)*x+1),0.).sum(1)
                grid,block=(1+(n-1)//32,),(32,)
                initial=[x]
                tail=[n,128]
            elif name=='mirror':
                ref=x+x.flip(1)
                grid,block=(n,),(128,)
                initial,tail=[x],[]
            elif name=='prefix':
                ref=x.view(-1,64).cumsum(-1)
                grid,block=(2*n,),(64,)
                initial,tail=[x],[]
            elif name=='lookup':
                ids=torch.randint(x.numel(),(n,131),generator=gen,dtype=torch.int32)
                ref=x.flatten()[ids.long()]
                initial,tail=[x,ids],[ids.numel()]
                grid,block=(2,),(32,)
            else:
                ref=x.reshape(n,8,16).permute(2,1,0)
                ref=torch.where(ref>0,ref.sqrt(),ref*.125)
                grid,block=(3,3,n),(7,3,1)
                initial,tail=[x],[16,8,n]
            buf=torch.full((ref.numel()+9,),-111,device='mps',dtype=ref.dtype)
            dst=buf[4:-5].view(ref.shape)
            args=[v.to('mps') for v in initial]+[dst]+tail
            times=[]
            for _ in range(6):
                torch.mps.synchronize()
                t=perf_counter()
                k.launch(grid,block,args,full=True)
                torch.mps.synchronize()
                times.append(1e3*(perf_counter()-t))
                torch.testing.assert_close(dst.cpu(),ref,rtol=1e-5,atol=.0001)
                assert (buf[:4]==-111).all() and (buf[-5:]==-111).all()
            if ref.dtype==torch.int32:
                assert torch.equal(dst.cpu(),ref)
            error=float((dst.cpu()-ref).float().norm()/ref.float().norm().clamp_min(1e-12))
            trials.append(dict(n=n,grid=grid,block=block,times=times,median=median(times[1:]),l2=error))
        print(name,k.blocks,k.instructions,trials[-1]['median'],flush=True)
        rows[name]=dict(source=hashlib.sha256(code.encode()).hexdigest(),blocks=k.blocks,inst=k.instructions,
                        compile_ms=cold,trials=trials)
    x=torch.arange(128,dtype=torch.float32,device='mps')
    ids=torch.arange(128,dtype=torch.int32,device='mps')
    z=torch.full_like(x,-82.)
    lookup=cuda(dict(kernels())['lookup'],'lookup')
    rejected(lambda:lookup.launch((1,),(32,),(x,ids,z,127),full=True),'coverage')
    rejected(lambda:lookup.launch((1,),(32,),(x,ids,x,128)),'alias')
    for i in (-1,128):
        ids[19]=i
        rejected(lambda:lookup.launch((1,),(32,),(x,ids,z,128)),'bounds')
    cycle=cuda(dict(kernels())['state'],'state')
    dst=torch.full_like(ids,-4)
    rejected(lambda:cycle.launch((1,),(128,),(ids,dst,128,50000)),'step limit')
    assert (dst==-4).all()
    src=dict(kernels())['mirror']
    for variant,msg in ((src.replace('y[i]','y[i/2]'),'overlapping'),
                        (src.replace('__syncthreads();',''),'shared-memory'),
                        (src.replace('__syncthreads();','if(j<100) __syncthreads();'),'divergent')):
        f=cuda(variant,'mirror')
        rejected(lambda:f.launch((1,),(128,),(x,z)),msg)
    assert (z==-82).all() and torch.equal(x.cpu(),torch.arange(128,dtype=x.dtype))
    (OUT/'kernels.json').write_text(json.dumps(dict(rows=rows,rejections=8,untouched=True),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
