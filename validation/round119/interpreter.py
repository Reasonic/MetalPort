"""Compare both MetalPort backends with captured Triton interpreter results."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from validation.round119.rows import ROOT,SRC,OUT
import metalport


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(mode,device):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    ref=json.loads((OUT/'triton.json').read_bytes())
    assert digest(SRC.read_bytes())=='a55d52499d2496a87665bcbaf2faa573b61138c68066164395a96653639a52a6'
    rows=[]
    with metalport.enable(device,root=SRC.parent,placement=mode) as ctx:
        import softmax
        assert SRC.resolve()==Path(softmax.__file__).resolve()
        for case in ref['rows']:
            r,w=case['shape']
            p=w+5
            raw=(ROOT/f'.cache/round119/ref-{w}.bin').read_bytes()
            assert digest(raw)==case['digest']
            target=np.frombuffer(raw,dtype=np.float32).reshape(2,r,p)
            t=np.arange(r*p,dtype=np.int32).reshape(r,p)
            x=((t%31)-14).astype(np.float32)/8
            dy=((t%13)-6).astype(np.float32)/4
            x[0,0]=25
            assert digest(x.tobytes()+dy.tobytes())==case['inputs']
            a,b=[torch.from_numpy(v).to(device)[:,:w] for v in (x,dy)]
            buffers=torch.full((2,r,p),-99.,device=device)
            y,dx=buffers[:,:,:w]
            kind='single' if w<=128 else 'multi'
            forward=getattr(softmax,f'_softmax_{kind}_block_forward_kernel')
            backward=getattr(softmax,f'_softmax_{kind}_block_backward_kernel')
            forward[(r,)](y,p,a,p,w,128)
            backward[(r,)](b,p,y,p,dx,p,w,128)
            actual=buffers.cpu().numpy()
            np.testing.assert_array_equal(actual[:,:,w:],target[:,:,w:])
            errors=[float(np.linalg.norm((v-u)[:,:w])/np.linalg.norm(u[:,:w])) for v,u in zip(actual,target)]
            assert max(errors)<1e-5,errors
            rows.append(dict(width=w,relative_l2=errors,padding=True))
        print(device,mode,rows)
        return dict(device=device,mode=mode,rows=rows,calls=dict(ctx.counts),fallback='0')


if __name__=='__main__':
    mode,device=sys.argv[1:]
    (OUT/f'ir-{mode}-{device}.json').write_text(json.dumps(run(mode,device),indent=2,allow_nan=False)+'\n')
