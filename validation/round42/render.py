"""Pinned upstream network and two-output renderer. No CUDA extension installation."""
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tarfile
from time import perf_counter
from types import SimpleNamespace
import typing

import numpy as np
from PIL import Image
import torch
import yaml
import metalport

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.cache/splat'
PROJECT=BASE/'splatter-image-78a6ad098e0cdc40c59c8ec98ca4fa439870fabd'
OUT=ROOT/'outputs/round42'
LOCK={'model.pth':'9f7aaf451fcbf655dc7ac2e1bd84751153957ac0b75eb7670b489bc88fd22832',
      'source.tgz':'d668ebba7fb46b5606853165196dbba01c711d91129b51fa413e1f9200449eed',
      'config.yaml':'045f7ef524e160a9af9d490ea22c4e9488e5727e96c7e497bd9f3caf49dbb68e'}


class Metadata:
    pass


def verify():
    for name,digest in LOCK.items():
        with (BASE/name).open('rb') as file:
            assert hashlib.file_digest(file,'sha256').hexdigest()==digest
    photo=PROJECT/'demo_examples/07_objaverse_backpack.png'
    with tarfile.open(BASE/'source.tgz') as tar:
        for path in [photo,*PROJECT.rglob('*.py')]:
            assert path.read_bytes()==tar.extractfile(str(path.relative_to(BASE))).read()
    return photo


def load():
    names=['nodes.AnyNode','base.Metadata','dictconfig.DictConfig','listconfig.ListConfig','base.ContainerMetadata']
    allowed=[(Metadata,'omegaconf.'+name) for name in names]
    with torch.serialization.safe_globals(allowed+[typing.Any,collections.defaultdict,dict,int,list]):
        return torch.load(BASE/'model.pth',map_location='cpu',mmap=True,weights_only=True)['model_state_dict']


def namespace(d):
    return SimpleNamespace(**{k:namespace(v) for k,v in d.items()}) if isinstance(d,dict) else d


def camera(deg,projection,device):
    a=math.radians(deg)
    c,s=math.cos(a),math.sin(a)
    view=torch.tensor([[c,0.,s,-2*s],[0.,1.,0.,0.],[-s,0.,c,2-2*c],[0.,0.,0.,1.]])
    center=-view[:3,:3].T@view[:3,3]
    return [t.to(device) for t in (view.T,(projection@view).T,center,torch.ones(3))]


def main(key):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    photo=verify()
    cfg=namespace(yaml.safe_load((BASE/'config.yaml').read_text()))
    image=Image.open(photo).convert('RGBA')
    canvas=Image.new('RGB',image.size,'white')
    canvas.paste(image,mask=image.getchannel('A'))
    x=torch.from_numpy(np.array(canvas.resize((128,128),Image.Resampling.LANCZOS))).float()/255
    cpu=key=='cpu'
    device='cpu' if cpu else 'mps'
    mode='source' if cpu else key.split('-')[0]
    sync=(lambda:None) if cpu else torch.mps.synchronize
    sys.path.insert(0,str(PROJECT))
    report=dict(device=device,placement=mode,fallback='0',lock=LOCK,views=[],torch=torch.__version__)
    state=load()
    with metalport.enable(device,root=PROJECT,placement=mode) as active:
        from gaussian_renderer import render_predicted
        from scene.gaussian_predictor import GaussianSplatPredictor
        from utils.graphics_utils import getProjectionMatrix
        start=perf_counter()
        model=GaussianSplatPredictor(cfg).eval()
        model.load_state_dict(state,strict=True)
        model=model.to(device)
        assert all(p.device.type==device and p.dtype==torch.float32 for p in model.parameters())
        fov=math.radians(cfg.data.fov)
        projection=getProjectionMatrix(cfg.data.znear,cfg.data.zfar,fov,fov)
        args=[v.to(device) for v in (x.permute(2,0,1)[None,None],torch.eye(4)[None,None],torch.tensor([[[1.,0.,0.,0.]]]))]
        sync()
        report['setup_ms']=(perf_counter()-start)*1000
        def predict():
            return {k:v[0] for k,v in model(*args).items()}
        def measure(fn):
            ms=[]
            for _ in range(1 if cpu else 6):
                sync()
                start=perf_counter()
                y=fn()
                sync()
                ms.append(1000*(perf_counter()-start))
            return y,ms
        pc,report['prediction_ms']=measure(predict)
        assert all(v.device.type==device and v.isfinite().all() for v in pc.values())
        report['points']=len(pc['xyz'])
        assert report['points']==16384
        for angle in (0,35,-60):
            params=camera(angle,projection,device)
            result,ms=measure(lambda:render_predicted(pc,*params,cfg))
            rgb,radii=result['render'],result['radii']
            assert rgb.device.type==radii.device.type==device and radii.dtype==torch.int32
            assert rgb.isfinite().all() and rgb.std()>.01 and rgb.shape==(3,128,128)
            assert torch.equal(result['visibility_filter'],radii>0)
            row=dict(angle=angle,ms=ms,visible=int((radii>0).sum()))
            path=OUT/f'control{angle}.pt'
            if cpu:
                assert not path.exists()
                torch.save((rgb,radii),path)
            else:
                y,r=torch.load(path,map_location='cpu',weights_only=True)
                delta=rgb.cpu()-y
                row.update(psnr=-10*math.log10(max(1e-16,float(delta.square().mean()))),
                           mae=float(delta.abs().mean()),max_abs=float(delta.abs().max()),
                           radii_differ=int((radii.cpu()!=r).sum()),visibility_differ=int(((radii.cpu()>0)!=(r>0)).sum()))
            report['views'].append(row)
            print(key,angle,{k:v for k,v in row.items() if k!='ms'},flush=True)
        report['calls']=dict(active.counts)
        if not cpu:
            assert active.counts['gaussian_rasterize/metal']==18
            report['live_bytes']=torch.mps.current_allocated_memory()
    (OUT/(key+'.json')).write_text(json.dumps(report,allow_nan=False))


if __name__=='__main__':
    main(sys.argv[1])
