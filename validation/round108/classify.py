"""Transfer two translated conditional activations across MobileNetV3 Small."""
from collections import Counter
from contextlib import ExitStack,nullcontext
import hashlib
import json
import os
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

import torch
from PIL import Image
import torchvision
import metalport
from measure import ROOT,OUT,DIR,BASE,callers,DECL,GATE,SWISH,HOST

MODEL=BASE/'mobilenet_v3_small-047dcff4.pth'
PHOTO=ROOT/'.cache/ports/sailboat.png'


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    callers()
    lock={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (MODEL,PHOTO)}
    assert lock[MODEL.name]=='047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f'
    assert lock[PHOTO.name]=='fb3e0641b48aa7984f470d14342f2f53b44d9efafc0910100da96b67cd236284'
    sync=torch.mps.synchronize
    start=perf_counter()
    model=torchvision.models.mobilenet_v3_small(weights=None)
    model.load_state_dict(torch.load(MODEL,map_location='cpu',weights_only=True))
    model.eval().to('mps')
    proc=torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()
    with Image.open(PHOTO) as im:
        image=proc(im.convert('RGB'))
        inputs=torch.stack([image,image.flip(-1)]).to('mps')
    kinds=(torch.nn.Hardsigmoid,torch.nn.Hardswish)
    sites=[sum(isinstance(m,kind) for m in model.modules()) for kind in kinds]
    assert sites==[9,19] and all(p.is_mps for p in model.parameters())
    sync()
    setup=perf_counter()-start
    originals=tuple(k.forward for k in kinds)
    trials=[[],[],[]]
    invocations=[[0,0] for _ in trials]
    errors=[[],[],[]]
    counts=Counter()
    def activation(module,x):
        assert x.is_mps and x.dtype==torch.float32
        i=kinds.index(type(module))
        invocations[k][i]+=1
        flat=x.contiguous().view(-1)
        if k==1:
            out=funcs[i](flat)
        else:
            out=torch.empty_like(flat)
            n=flat.numel()
            raw[i](((n+127)//128,),(128,),(cp.ndarray(flat),cp.ndarray(out),np.int32(n)))
        assert out.is_mps and out.shape==flat.shape
        result=out.view_as(x)
        return x.copy_(result) if module.inplace else result

    import numpy as np
    with torch.inference_mode():
        for step in range(7):
            for j in range(3):
                k=(step+j)%3
                with metalport.enable('mps',root=DIR,placement=mode) if k else nullcontext() as ctx:
                    with ExitStack() as hooks:
                        if k:
                            import raw108
                            cp=raw108.cp
                            raw=(raw108.gate,raw108.swish)
                            if k==1:
                                funcs=[raw108.checked(DECL,src+HOST,'activate').activate for src in (GATE,SWISH)]
                            for cls in kinds:
                                hooks.enter_context(patch.object(cls,'forward',activation))
                        sync()
                        start=perf_counter()
                        logits=model(inputs)
                        sync()
                        trials[k].append(1000*(perf_counter()-start))
                        assert logits.is_mps and torch.isfinite(logits).all()
                        if k:
                            counts.update(ctx.counts)
                    output=logits.cpu()
                    if not step and not k:
                        ref=output
                        top=ref.topk(5).indices
                    assert torch.equal(output.topk(5).indices,top)
                    err=float((output-ref).norm()/ref.norm())
                    assert err<1e-4,err
                    errors[k].append(err)
    assert tuple(k.forward for k in kinds)==originals
    assert invocations==[[0,0],[63,133],[63,133]]
    return dict(mode=mode,fallback='0',device='mps',sites=sites,invocations=invocations,
                errors=errors,top5=top.tolist(),hashes=lock,setup_s=setup,torchvision=torchvision.__version__,
                logits_sha256=hashlib.sha256(ref.numpy().tobytes()).hexdigest(),
                first=[t.pop(0) for t in trials],warm=trials,median=list(map(median,trials)),
                calls=dict(counts))


if __name__=='__main__':
    mode=sys.argv[1]
    result=run(mode)
    print(mode,result['median'],result['sites'],result['calls'])
    (OUT/f'classify-{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
