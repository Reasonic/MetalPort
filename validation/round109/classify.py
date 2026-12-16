"""Compute a separate KL input derivative on real logits from a frozen classifier."""
import hashlib
import json
import os
from statistics import median
import sys
from time import perf_counter

import torch
import torchvision
from PIL import Image
from measure import HERE,ROOT,OUT,extract
import metalport


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    device='cpu' if mode.startswith('cpu-') else 'mps'
    if device=='cpu':
        torch.set_num_threads(1)
    placement=mode.split('-')[-1]
    sync=torch.mps.synchronize if device=='mps' else lambda:None
    lock=json.loads((ROOT/'evidence/round108/host.json').read_bytes())['hashes']
    weights=ROOT/'.cache/round108/mobilenet_v3_small-047dcff4.pth'
    photo=ROOT/'.cache/ports/sailboat.png'
    for path in (photo,weights):
        assert hashlib.sha256(path.read_bytes()).hexdigest()==lock[path.name]
    digest=extract()
    t=perf_counter()
    model=torchvision.models.mobilenet_v3_small(weights=None)
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    model.eval().to(device)
    with Image.open(photo) as im:
        x=torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()(im.convert('RGB'))
    batch=torch.stack([x,x.flip(-1)]).to(device)
    sync()
    setup=perf_counter()-t
    with torch.no_grad():
        t=perf_counter()
        logits=model(batch)
        sync()
        forward=perf_counter()-t
    assert logits.device.type==device and logits.shape==(2,1000)
    scores=logits.cpu().double().log_softmax(-1)
    rows=[]
    controls=[]
    for flag in (False,True):
        target=(scores if flag else scores.exp()).float()
        prediction=scores.flip(0).requires_grad_()
        loss=torch.nn.functional.kl_div(prediction,target.double(),reduction='sum',log_target=flag)
        gold,=torch.autograd.grad(loss,prediction)
        controls.append((flag,target,gold))
    with metalport.enable(device,root=HERE,placement=placement) as ctx:
        from loss109 import _kldiv_kernel_backward as fn
        for flag,target,gold in controls:
            a=target.to(device)
            out=torch.empty_like(a)
            trials=[[],[]]
            for step in range(7):
                for j in (step%2,1-step%2):
                    sync()
                    t=perf_counter()
                    if j:
                        fn[(2,)](a,1000,out,1000,1000,128,log_target=flag)
                    else:
                        out.copy_(-a.exp() if flag else -a)
                    sync()
                    trials[j].append(1000*(perf_counter()-t))
                    assert out.device.type==device
                    err=float((out.cpu().double()-gold).norm()/gold.norm())
                    assert err<2e-6
                    if j:
                        error=err
            rows.append(dict(log=flag,l2=error,first=[v.pop(0) for v in trials],
                             warm=trials,median=list(map(median,trials))))
        return dict(mode=placement,device=device,sha256=digest,fallback='0',setup_s=setup,forward_s=forward,
                    top5=logits.cpu().topk(5).indices.tolist(),rows=rows,calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    r=run(mode)
    (OUT/f'classify-{mode}.json').write_text(json.dumps(r,allow_nan=False,indent=2)+'\n')
    print(r['calls'],r['top5'])
