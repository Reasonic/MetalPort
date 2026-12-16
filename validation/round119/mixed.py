"""Keep a native MPS control failure isolated from the new path."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round119'


def child(mode):
    import torch
    import metalport
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    sys.path.insert(0,str(Path(__file__).parent/'callers'))
    with torch.inference_mode(),metalport.enable('mps',placement='source',root=Path(__file__).parent/'callers') as ctx:
        import decode119
        q=torch.zeros(1,3,14,64,dtype=torch.bfloat16,device='cpu')
        k=torch.zeros(1,2,4097,64,dtype=q.dtype,device='cpu')
        mask=torch.zeros(3,4097,dtype=torch.float32,device='cpu')
        mask[0,:]=-torch.inf
        x=decode119.place(q,k,torch.ones_like(k),mask)
        torch.mps.synchronize()
        print('placed',flush=True)
        y=decode119.decode(*x)
        torch.mps.synchronize()
        assert y.is_mps and y[:,:,0].count_nonzero()==0 and (y[:,:,1:]==1).all()
        print(json.dumps(dict(ctx.counts)))


if __name__=='__main__':
    # Affected PyTorch builds can segfault inside the old SDPA path.
    if sys.argv[1:]!=['--include-crash-control']:
        child('current')
    else:
        results={}
        for mode in ('current','before'):
            folder=ROOT if mode=='current' else ROOT/'.cache/round119/before'
            run=subprocess.run([sys.executable,'-B',__file__,mode],capture_output=True,
                               env=dict(os.environ,PYTHONPATH=str(folder)),timeout=45)
            assert run.stdout.startswith(b'placed')
            data=dict(returncode=run.returncode,placed=True)
            if not run.returncode:
                data['calls']=json.loads(run.stdout.splitlines()[-1])
            else:
                assert mode=='before' and run.returncode in (-11,-6),run.stderr[-400:]
            results[mode]=data
        print(results)
        (OUT/'mixed.json').write_text(json.dumps(results,indent=2)+'\n')
