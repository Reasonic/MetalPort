"""Score actual CLI artifacts independently of resident timing."""
from run import B,ROOT,OUT,E,HERE,sha,sys,json,competitors,entry,lock
import numpy as np
import cv2, torch
from pathlib import Path
sys.path[:0]=[str(B/'deps'),str(B/'yolo')]
from yolox.utils import postprocess

def yolo(base,path):
    def result(d):
        raw=np.load(d/'raw.npy',allow_pickle=False)
        assert raw.shape==(1,8400,85) and np.isfinite(raw).all()
        det=postprocess(torch.from_numpy(raw),80,.3,.45,True)[0].numpy()
        det[:,:4]/=640/768
        video,=(d/'YOLOX_outputs').rglob('dog.avi')
        cap=cv2.VideoCapture(str(video))
        ok,img=cap.read()
        assert ok and img.shape==(576,768,3) and not cap.read()[0]
        cap.release()
        return det,img
    a,x=result(base)
    b,y=result(path)
    assert a.shape==b.shape and len(b)>0 and np.array_equal(a[:,6],b[:,6])
    box=float(np.max(abs(a[:,:4]-b[:,:4])))
    confidence=float(np.max(abs(a[:,4]*a[:,5]-b[:,4]*b[:,5])))
    assert box<.1 and confidence<.001 and np.abs(x.astype(float)-y).mean()<1.
    return dict(detections=len(a),class_ids=b[:,6].astype(int).tolist(),max_box_px=box,max_score_error=confidence,
                frame_changed_values=int(np.count_nonzero(x!=y)),raw_sha256=sha(path/'raw.npy'),frame_sha256=sha(next((path/'YOLOX_outputs').rglob('dog.avi'))))

def sam(base,path):
    def masks(d):
        folder=d/'masks/dog'
        meta=np.loadtxt(folder/'metadata.csv',delimiter=',',skiprows=1,ndmin=2)
        masks=np.array([cv2.imread(str(folder/f'{i}.png'),0)>0 for i in range(len(meta))])
        assert len(list(folder.glob('*.png')))==len(meta)>0 and np.isfinite(meta).all()
        assert np.array_equal(masks.sum((1,2)),meta[:,1])
        return meta,masks
    a,x=masks(base)
    b,y=masks(path)
    assert a.shape==b.shape and np.array_equal(a[:,2:8],b[:,2:8])
    iou=(x&y).sum((1,2))/(x|y).sum((1,2))
    assert iou.min()>.99 and np.max(abs(a[:,8:10]-b[:,8:10]))<.001
    return dict(count=len(x),iou=iou.tolist(),pixels_changed=int(np.count_nonzero(x!=y)),max_score_error=float(abs(a[:,8:10]-b[:,8:10]).max()),
                hashes={f.name:sha(f) for f in sorted((path/'masks/dog').glob('*'))})

def swin(base,path):
    scores={}
    def psnr(x,y):
        mse=((x.astype(float)-y)**2).mean()
        return float(10*np.log10(255**2/mse)) if mse else None
    for f in sorted((base/'results').rglob('*.png')):
        candidate=path/f.relative_to(base)
        gt=B/'swin/testsets/Set5/HR'/(f.stem.split('_')[0]+'.png')
        x,y,z=[cv2.imread(str(p)) for p in [f,candidate,gt]]
        assert x.shape==y.shape==z.shape and np.std(y)>1
        error=abs(x.astype(float)-y)
        assert error.max()<=1
        scores[f.name]=dict(sha256=sha(candidate),max_delta=int(error.max()),changed=int(np.count_nonzero(error)),
                            channels=error.size,cpu_psnr_db=psnr(x,y),gt_psnr_db=psnr(y[2:-2,2:-2],z[2:-2,2:-2]))
    assert len(scores)==5
    return dict(images=scores,mean_rgb_psnr_db=float(np.mean([r['gt_psnr_db'] for r in scores.values()])),
                changed=sum(r['changed'] for r in scores.values()),total=sum(r['channels'] for r in scores.values()))

def score():
    lock()
    previous=json.loads((ROOT/'evidence/round15/competitors.json').read_text())
    for k,h in previous['archive_sha256'].items():assert sha(ROOT/'.cache/compare'/(k+'.tgz'))==h
    report=dict(host=previous['host'],competitors=previous['competitors'],model_lock_sha256=sha(HERE/'lock.json'),
                runtime_sha256={p.name:sha(p) for p in sorted((ROOT/'metalport').glob('*.py'))},
                conditions='Weights only. Strict MPS runs disable implicit fallback. Competitor defaults import shim first with fallback unset. Only final SAM enables exact_fp32_inputs.',
                cli={})
    for k in entry:
        group=report['cli'][k]={}
        base=OUT/'cpu'/k/'cpu'
        for phase,modes in [('cpu',['cpu']),('initial',['source','dynamic']),('final',['source','dynamic']),
                            ('other',competitors+(['native'] if k=='sam' else [])),('defaults',competitors)]:
            if phase=='initial' and not (OUT/phase).exists():
                continue
            group[phase]={}
            for mode in modes:
                path=OUT/phase/k/mode
                row=group[phase][mode]=json.loads((path/'status.json').read_text())
                if row['exit']:
                    assert phase in ['initial','other','defaults']
                    continue
                assert (phase=='defaults' or row['fallback']=='0') and row['device']==('cpu' if mode=='cpu' else 'mps')
                if k=='yolo' and mode!='cpu':
                    assert row['placement']['profile_or_cpu']==row['placement']['Conv2d']==83
                row['quality']={'sam':sam,'swin':swin,'yolo':yolo}[k](base,path)
        assert group['final']['source']['quality']==group['final']['dynamic']['quality']
        q=group['final']['source']['quality']
        print(k,{t:v for t,v in q.items() if 'sha256' not in t and t not in ['hashes','images']})
    text=json.dumps(report,indent=2,allow_nan=False)+'\n'
    assert not any(s in text for s in ['/Users/','/private/','/opt/','.cache/'])
    (E/'validation.json').write_text(text)
if __name__=='__main__':score()
