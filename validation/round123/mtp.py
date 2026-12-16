"""Launch two upstream static JIT methods directly with their original helper."""
from pathlib import Path
import hashlib
import json
import sys
import torch
from metalport.compiler import compile_triton
from metalport.runtime import session
from warp import OUT


@torch.inference_mode()
def main(path,cmd):
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha=='2c8084f83c8842873f2ca3cbd9a51e020dafbbd0d136d94893f09b88091084f6'
    head,mtp=[compile_triton(path,name+'.kernel',command=cmd) for name in
              ('MTPSharedHeadRMSNormKernel','FusedMTPInputRMSNormKernel')]
    rows=[]
    generator=torch.Generator().manual_seed(1823)
    with session('mps') as calls:
        for d in (113,512,1024):
            for dt in (torch.float32,torch.bfloat16,torch.float16):
                for n in (1,23):
                    def rand(*shape):
                        return torch.randn(shape,generator=generator).to(dt)
                    x,prev,w,h=rand(n,d),rand(n,3,d),rand(d),rand(d)
                    pos=torch.arange(n,dtype=torch.int64)*2**33
                    pos[::5]=0
                    def norm(a,b):
                        return (a.float()*torch.rsqrt(a.float().square().mean(-1,keepdim=True)+1.e-5)*b.float()).to(dt)
                    ref=norm(x,w)
                    active=ref.masked_fill(pos[:,None]==0,0)
                    xx,pp,ww,hh,idx=[t.to('mps') for t in (x,prev,w,h,pos)]
                    y,z,v=torch.empty_like(xx),torch.empty_like(xx),torch.empty_like(pp)
                    opts=dict(eps=1.e-5,HIDDEN=d,BLOCK_SIZE=1<<(d-1).bit_length(),num_warps=4)
                    head[(n,)](xx,ww,y,**opts)
                    mtp[(n,4)](xx,idx,pp,ww,hh,z,v,HC_MULT=3,**opts)
                    assert z[pos.to('mps')==0].count_nonzero()==0
                    errors=[]
                    for a,b in ((y,ref),(z,active),(v,norm(prev,h))):
                        a,b=a.cpu().float(),b.float()
                        err=float((a-b).norm()/b.norm().clamp_min(1))
                        assert err<{torch.float32:3e-6,torch.float16:.001,torch.bfloat16:.008}[dt],err
                        errors.append(err)
                    print(n,d,dt,errors,flush=True)
                    rows.append(dict(n=n,d=d,dtype=str(dt),errors=errors))
        assert calls['compiler/llvm_metal']==36
        (OUT/'mtp.json').write_text(json.dumps(dict(rows=rows,calls=calls,source=sha),indent=2)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2:])
