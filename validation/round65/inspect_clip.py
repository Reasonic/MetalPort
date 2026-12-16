"""Frame-level checks on the uncompressed Wan outputs."""
from pathlib import Path
import json
import hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round65'


def check(p,preview=False):
    raw=np.load(p,allow_pickle=False)
    rec=json.loads(p.with_suffix('.json').read_bytes())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==rec.get('sha256',rec.get('output_sha256'))
    assert np.isfinite(raw).all() and raw.shape==(1,17,3,192,320) and raw.min()>=0 and raw.max()<=1
    x=raw[0].transpose(0,2,3,1)
    motion=np.abs(np.diff(x,axis=0)).mean(axis=(1,2,3))
    def seam(axis,step):
        d=np.abs(np.diff(x,axis=axis)).mean(axis=(0,3,3-axis))
        boundary=np.arange(1,len(d)+1)%step==0
        return float(d[boundary].mean()/d[~boundary].mean())
    if preview:
        from PIL import Image
        for i in [0,8,16]:
            Image.fromarray(np.rint(255*x[i]).astype('uint8')).save(OUT/f'{p.stem}-{i}.png')
    return dict(mae=float(motion.mean()),worst_step=float(motion.max()),
                clipped=float(((x==0)|(x==1)).mean()),exposure=x.mean(axis=(1,2,3)).tolist(),
                edge_ratio={str(n):[seam(a,n) for a in (1,2)] for n in (16,32)})


if __name__=='__main__':
    for p in [ROOT/'outputs/round51/clip-source.npy',*sorted(OUT.glob('*.npy'))]:
        r=check(p,True)
        print(p.stem,'motion',r['mae'],'clipped',r['clipped'],'seams',r['edge_ratio'])
