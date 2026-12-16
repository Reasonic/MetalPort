"""Check the padding issue in a separate Triton reduction and scan caller."""
from pathlib import Path
import os
import sys
import json
import torch
import metalport

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round44'
DIR=ROOT/'.cache/round44/scan'
CALLER='''import triton
import triton.language as tl
import torch.nn.functional as F

def padded(x,left,right):
    return F.pad(x,(left,right),value=-0.25)

@triton.jit
def scan(src, dest, total, n, B: tl.constexpr):
    p=tl.program_id(0)
    i=p*B+tl.arange(0,B)
    valid=i<n
    x=tl.load(src+i,mask=valid,other=0)
    y=tl.cumsum(x.to(tl.float32),axis=0)
    z=tl.sum(x.to(tl.float32),0)
    tl.store(dest+i,y,mask=valid)
    tl.store(total+p,z)

@triton.jit
def largest(src, dest, n, B: tl.constexpr):
    p=tl.program_id(0)
    i=p*B+tl.arange(0,B)
    valid=i<n
    x=tl.load(src+i,mask=valid,other=-float("inf"))
    z=tl.max(x.to(tl.float32),axis=0)
    tl.store(dest+p,z)
'''


def run(mode):
    old=mode=='before'
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert Path(metalport.__file__).resolve().parent==(ROOT/'.cache/round44/before' if old else ROOT)/'metalport'
    DIR.mkdir(exist_ok=True)
    (DIR/'scan44.py').write_text(CALLER)
    sys.path.insert(0,str(DIR))
    rows=[]
    with metalport.enable('mps',root=DIR,placement='source' if old else mode) as active:
        import scan44
        for n in (65,1048587):
            for dt in (torch.float32,torch.float16,torch.bfloat16):
                x=torch.arange(n).remainder(11).sub(5).to(dt)
                t=x.to('mps')
                m=(n+63)//64
                padded=scan44.padded(t,3,7)
                y=t.new_empty(n)
                z=t.new_empty(m)
                scan44.scan[(m,)](t,y,z,n,64)
                maximum=t.new_empty(m)
                scan44.largest[(m,)](t,maximum,n,64)
                torch.mps.synchronize()
                assert y.is_mps and z.is_mps and padded.is_mps
                tile=torch.nn.functional.pad(x.float(),(0,-n%64)).view(-1,64)
                row=dict(n=n,dtype=str(dt),padding=int((padded.cpu()!=torch.nn.functional.pad(x,(3,7),value=-.25)).sum()),
                    scan=int((y.cpu()!=tile.cumsum(1).flatten()[:n].to(dt)).sum()),
                    maximum=int((maximum.cpu()!=torch.nn.functional.pad(x.float(),(0,-n%64),value=-torch.inf).view(-1,64).amax(1).to(dt)).sum()),
                    total=int((z.cpu()!=tile.sum(1).to(dt)).sum()))
                rows.append(row)
                print(row)
    return dict(mode=mode,device='mps',fallback='0',rows=rows,calls=dict(active.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/('scan-'+mode+'.json')).write_text(json.dumps(run(mode),allow_nan=False))
