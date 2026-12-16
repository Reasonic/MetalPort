"""Faster R-CNN transfer test with a validation-only interface bridge."""
from pathlib import Path
import os
import sys
import json
import hashlib
from statistics import median
from time import perf_counter
from unittest.mock import patch
from contextlib import ExitStack

import torch
import torchvision as tv
from torchvision.ops import poolers,boxes
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from PIL import Image
import metalport

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
B=ROOT/'.cache/round29'
LOCK={'dog.jpg':'828986ba0cdd909e3f6029d357938efba67d236350f724224b2e45cf0af0841f',
      'detector.pth':'907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5',
      'mmcv.tgz':'13b2bdab6e97799177dee568efdb2ae0bb48b1dc924a8b617416ee8a392e5348'}


@torch.inference_mode()
def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    for k,v in LOCK.items():
        assert hashlib.sha256((B/k).read_bytes()).hexdigest()==v
    assert not torch.serialization.get_unsafe_globals_in_checkpoint(B/'detector.pth')
    weights=tv.models.detection.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
    assert weights.url.endswith('-907ea3f9.pth')
    state=torch.load(B/'detector.pth',map_location='cpu',weights_only=True)
    with patch.object(type(weights),'get_state_dict',return_value=state):
        net=fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights)
    net.eval()
    image=tv.transforms.functional.to_tensor(Image.open(B/'dog.jpg').convert('RGB'))
    device='cpu' if mode=='cpu' else 'mps'
    sync=torch.mps.synchronize if device=='mps' else lambda:None
    report=dict(mode=mode,device=device,torch=torch.__version__,vision=tv.__version__,fallback='0',sha256=LOCK,images=[])
    with ExitStack() as stack:
        if mode in ('source','dynamic'):
            active=stack.enter_context(metalport.enable(device,placement=mode,root=HERE))
            import bridge
            stack.enter_context(patch.object(poolers,'roi_align',bridge.pool))
            stack.enter_context(patch.object(boxes,'batched_nms',bridge.suppress))
            net=bridge.place(net)
        else:
            net.to(device)
        assert all(p.device.type==device for p in net.parameters())
        hits={}
        def check(m,x,y):
            assert all(t.device.type==device for t in (y if isinstance(y,tuple) else [y]))
            key=type(m).__name__
            hits[key]=hits.get(key,0)+1
        for module in (net.roi_heads.box_roi_pool,net.roi_heads.box_predictor,net.backbone.body['0']):
            h=module.register_forward_hook(check)
            stack.callback(h.remove)
        for img in (image,image.flip(2)):
            img=img.to(device)
            def forward():
                return net([img])[0]
            out=bridge.forward(net,img) if mode in ('source','dynamic') else forward()
            assert len(out['labels']) and all(t.device.type==device and t.isfinite().all() for t in out.values())
            times=[]
            for j in range(5):
                sync()
                start=perf_counter()
                y=forward()
                sync()
                times.append((perf_counter()-start)*1000)
                torch.testing.assert_close(y,out)
            report['images'].append(dict(ms=times,median_ms=median(times),
                                          **{k:t.cpu().tolist() for k,t in out.items()}))
            print(mode,times, out['labels'].tolist(),flush=True)
        if mode in ('source','dynamic'):
            report['calls']=dict(active.counts)
            assert (active.counts['roi_align/metal'] or active.counts['roi_align/torchvision']) and active.counts['nms/torchvision']
        report['placement']=hits
    dest=ROOT/'outputs/round29'/os.environ.get('TRIAL','')
    dest.mkdir(exist_ok=True,parents=True)
    (dest/f'{mode}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(sys.argv[1])
