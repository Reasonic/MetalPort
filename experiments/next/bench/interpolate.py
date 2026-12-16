"""Reconstruct held-out odd frames and compare a cheaper nine-frame sampler."""
import os,sys,time,json
from video import root,out
os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='0'
import validate_real as validate
import torch,numpy as np,metalport
from PIL import Image,ImageDraw
p=validate.CACHE/'sepconv'
for path,info in validate.LOCK.items():
    if path.startswith('sepconv/') or path.endswith('checkpoints/sepconv-lf'):
        validate.check(validate.CACHE/path,info)
os.environ['TORCH_HOME']=str(validate.CACHE/'hub')
sys.path.insert(0,str(p))
results={}
def measure(a,b):
    diff=a.astype(float)-b.astype(float)
    return {'odd_psnr':10*np.log10(255**2/np.mean(diff[1::2]**2)),
            'psnr':10*np.log10(255**2/np.mean(diff**2)),
            'temporal_mae':float(abs(np.diff(diff,axis=0)).mean())}
def prepare(frame):
    return torch.from_numpy(np.ascontiguousarray(frame[:,:,::-1].transpose(2,0,1))).float()/255.
def interpolate(images):
    result=np.empty((17,*images.shape[1:]),np.uint8)
    result[::2]=images
    for i,(a,b) in enumerate(zip(images,images[1:])):
        mid=run.estimate(prepare(a),prepare(b)).clip(0.,1.)
        assert torch.isfinite(mid).all().item()
        result[2*i+1]=(255*mid.numpy().transpose(1,2,0)[:,:,::-1]).astype(np.uint8)
    return result
with metalport.enable('mps',root=p,tune_metal=True) as active:
    import run
    frames=np.load(out/'reference-0.npy')
    t=time.perf_counter()
    run.estimate(prepare(frames[0]),prepare(frames[2]))
    torch.mps.synchronize()
    results['calibration_and_load_s']=time.perf_counter()-t
    assert next(run.netNetwork.parameters()).is_mps
    for idx in [0,2,3]:
        ref=np.load(out/f'reference-{idx}.npy')
        for name,images in [('even',ref[::2]),('nine',np.load(out/f'trial-nine-{idx}.npy'))]:
            t=time.perf_counter()
            rgb=interpolate(images)
            torch.mps.synchronize()
            elapsed=time.perf_counter()-t
            row=results[f'{idx}-{name}']=dict(seconds=elapsed,**measure(rgb,ref))
            print(idx,name,row,flush=True)
            np.save(out/f'trial-interp-{name}-{idx}.npy',rgb)
    results['calls']=dict(active.counts)
(root/'evidence/next/interpolation.json').write_text(json.dumps(results,indent=2))
