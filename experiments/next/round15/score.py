"""Compare files and decoded detector predictions against matched CPU controls."""
from run import OUT,ROOT,B,models,sha,json,sys
from PIL import Image
import numpy as np
from scipy.io import wavfile
from scipy.optimize import linear_sum_assignment
import torch
sys.path.insert(0,str(B/'Pytorch_Retinaface'))
from data import cfg_mnet
from layers.functions.prior_box import PriorBox
from utils.box_utils import decode,decode_landm
from utils.nms.py_cpu_nms import py_cpu_nms

def detections(path):
    w,h=Image.open(B/'Pytorch_Retinaface/curve/test.jpg').size
    p=PriorBox(cfg_mnet,image_size=(h,w)).forward()
    with np.load(path/'prediction.npz',allow_pickle=False) as raw:
        loc,conf,landmarks=[torch.from_numpy(raw[k][0]) for k in raw.files]
    assert torch.isfinite(loc).all() and torch.isfinite(conf).all() and torch.isfinite(landmarks).all()
    boxes=decode(loc,p,cfg_mnet['variance']).numpy()*np.array([w,h]*2,dtype=np.float32)
    points=decode_landm(landmarks,p,cfg_mnet['variance']).numpy()*np.array([w,h]*5,dtype=np.float32)
    scores=conf[:,1].numpy()
    idx=np.where(scores>0.02)[0]
    idx=idx[scores[idx].argsort()[::-1][:5000]]
    det=np.column_stack((boxes,scores))[idx]
    keep=py_cpu_nms(det,.4)[:750]
    pred=np.column_stack((det[keep],points[idx][keep]))
    return pred[pred[:,4]>=.6]

def image(f):return np.asarray(Image.open(f)).astype(np.float64)
def error(ref,x):
    assert ref.shape==x.shape and ref.std()>0 and x.std()>0
    d=abs(ref-x)
    return dict(max_abs=float(d.max()),mae=float(d.mean()),changed_values=int(np.count_nonzero(d)),
                psnr_db=float(10*np.log10(255**2/np.mean(d*d))) if d.any() else None)
def evaluate(name,ref,d):
    if name=='retina':
        a,b=detections(ref),detections(d)
        assert len(a)==len(b)>0
        left,right=linear_sum_assignment(np.linalg.norm(a[:,None,:4]-b[None,:,:4],axis=-1))
        delta=np.abs(a[left]-b[right])
        assert delta.max()<0.1
        return dict(count=len(a),rounded_coordinates_changed=int((a[left].astype(int)!=b[right].astype(int)).sum()),
                    display_scores_changed=sum(f'{v:.4f}'!=f'{w:.4f}' for v,w in zip(a[left,4],b[right,4])),
                    box_max_px=float(delta[:,:4].max()),confidence_max=float(delta[:,4].max()),
                    landmark_max_px=float(delta[:,5:].max()),annotated_jpeg=error(image(ref/'project/test.jpg'),image(d/'project/test.jpg')))
    if name=='melgan':
        result=[]
        for f in sorted((ref/'audio').glob('*.wav')):
            rate,y=wavfile.read(f)
            sr,z=wavfile.read(d/'audio'/f.name)
            assert rate==sr==22050 and y.shape==z.shape==(44288,) and y.std()>50 and y.dtype==z.dtype==np.int16
            diff=y.astype(float)-z
            assert abs(diff).max()<=2
            result.append(dict(samples=len(y),sample_rate=sr,max_abs_pcm=float(abs(diff).max()),
                snr_db=float(20*np.log10(np.linalg.norm(y)/np.linalg.norm(diff))) if diff.any() else None))
        assert len(result)==2
        return result
    if name=='dce':
        result={}
        for f in sorted((ref/'project/data/result').glob('*/*')):
            out=error(image(f),image(d/f.relative_to(ref)))
            assert out['mae']<1
            result[str(f.relative_to(ref/'project/data/result'))]=out
        assert len(result)==6
        return result
    result={}
    for folder in ['alpha','foreground']:
        a,b=[np.stack([image(p) for p in sorted((path/folder).glob('*.png'))]) for path in [ref,d]]
        assert len(a)==12 and a.shape[1:3]==(180,320)
        result[folder]=dict(**error(a,b),temporal_mae=float(np.abs(np.diff(a-b,axis=0)).mean()))
        assert result[folder]['mae']<0.1
    return result

def record(p):
    d=json.loads((p/'status.json').read_text())
    if d['exit']==0:
        d.update(json.loads((p/'observed.json').read_text()))
        assert d['fallback']=='0'
    return d
def outputs(name,folder):
    paths={'dce':'project/data/result/*/*','melgan':'audio/*.wav','retina':'project/test.jpg','rvm':'*/*.png'}
    return {str(p.relative_to(folder)):sha(p) for p in sorted(folder.glob(paths[name]))}
if __name__=='__main__':
    data={}
    for name in models:
        ctrl=OUT/'release'/name/('native-cpu' if name in ['rvm','retina'] else 'dynamic-cpu')
        row=data[name]=dict(cpu=record(ctrl))
        for tag in ['release','final']:
            pairs=row[tag]={}
            for mode in ['dynamic','source']:
                path=OUT/tag/name/(mode+'-mps')
                r=pairs[mode]=record(path)
                if r['exit']==0:
                    assert r['device']=='mps'
                    r.update(checks=evaluate(name,ctrl,path),output_hashes=outputs(name,path))
                    assert r['output_hashes']
                else:assert tag=='release' and name=='retina'
            if pairs['dynamic']['exit']==0:
                assert pairs['dynamic']['output_hashes']==pairs['source']['output_hashes']
            if tag=='final' and name!='retina':
                assert pairs['source']['output_hashes']==row['release']['source']['output_hashes']
        print(name,row['final']['source']['checks'])
    (ROOT/'evidence/round15/validation.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
