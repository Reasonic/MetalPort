"""Resident BasicVSR++ benchmark. Inputs stay local, only measurements are saved."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import time

from meter import measure

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from basicvsr import load_model, DIGEST
from metalport.runtime import session
import cv2
import numpy as np
import torch


def main(dest):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0' and torch.backends.mps.is_available()
    ref=json.loads((ROOT/'evidence/performance/reds4.json').read_text())
    assert ref['checkpoint_sha256']==DIGEST
    archive=ROOT/'.cache/reds4.tar.gz'
    with archive.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==ref['dataset_sha256']
    dest.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    names = ('000','011','015','020')
    pending=[k for k in names if not (dest/f'reds-{k}.json').exists()]
    if not pending:return
    data={}
    with tarfile.open(archive,'r|gz') as tar:
        for f in tar:
            if f.isfile() and f.name.endswith('.png') and f.name.startswith('REDS4/'):
                data[f.name]=tar.extractfile(f).read()
    def frame(k,i,folder):
        buf=data[f'REDS4/{folder}/{k}/{i:08d}.png']
        return cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
    with session('mps'):
        net=load_model().to('mps').optimize()
        assert all(t.is_mps for t in net.parameters())
        for k in pending:
            rgb=np.stack([frame(k,i,'sharp_bicubic') for i in range(100)])
            x=torch.from_numpy(rgb).permute(0,3,1,2).contiguous().float().div_(255)[None].to('mps')
            assert x.shape==(1,100,3,180,320) and x.is_mps
            for _ in range(2):
                net(x[:,:16])
                torch.mps.synchronize()
            y,row=measure(lambda:net(x),torch.mps.synchronize,seconds=0,batch=100)
            assert y.shape==(1,100,3,720,1280) and y.is_mps
            scores=[]
            for i in range(100):
                t=y[0,i].cpu()
                assert t.isfinite().all()
                pred=t.clamp(0,1).mul(255).round().permute(1,2,0).numpy()
                mse=np.square(pred-frame(k,i,'GT'),dtype=np.float64).mean()
                scores.append(float(10*np.log10(255**2/mse)))
            psnr=sum(scores)/len(scores)
            assert abs(psnr-ref['modes']['fast'][k]['psnr_db']) < .001, (psnr,k)
            row.update(clip=k,psnr_db=psnr,device='mps',fallback=False,torch=torch.__version__)
            (dest/f'reds-{k}.json').write_text(json.dumps(row,allow_nan=False)+'\n')
            print(k, 'W %.2f, J/frame %.3f, frames/Wh %.0f, PSNR %.4f' %
                  (row['watts'],row['joules_per_item'],row['items_per_wh'],psnr),flush=True)
            del x,y


if __name__=='__main__':
    main(Path(sys.argv[1]))
