"""Replace only ReLU6 in memory for the duration of an image classifier trial."""
import hashlib
import json
import os
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

import torch
from PIL import Image
import metalport
from measure import ROOT,OUT,DIR,callers,DECL,CUDA,HOST

MODEL=ROOT/'.cache/ports/classify'
PHOTO=ROOT/'.cache/ports/sailboat.png'


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    from transformers import AutoImageProcessor,AutoModelForImageClassification
    callers()
    lock={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
          (MODEL/'model.safetensors',PHOTO,MODEL/'config.json',MODEL/'preprocessor_config.json')}
    assert lock['model.safetensors']=='94f61c6902b411e6b730cfe2443c8b2d983a2d50d289c4bd7083e0583ccdfe76'
    assert lock[PHOTO.name]=='fb3e0641b48aa7984f470d14342f2f53b44d9efafc0910100da96b67cd236284'
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=DIR,placement=mode) as ctx:
        start=perf_counter()
        import raw106,vector106
        inline=raw106.checked(DECL,CUDA+HOST,'cap').cap
        model=AutoModelForImageClassification.from_pretrained(MODEL,local_files_only=True).eval().to('mps')
        proc=AutoImageProcessor.from_pretrained(MODEL,local_files_only=True)
        with Image.open(PHOTO) as im:
            inputs=proc(images=im.convert('RGB'),return_tensors='pt').pixel_values.to('mps')
        sites=sum(isinstance(m,torch.nn.ReLU6) for m in model.modules())
        assert sites>0 and all(p.is_mps for p in model.parameters())
        sync()
        setup=perf_counter()-start
        original=torch.nn.ReLU6.forward
        trials=[[],[],[]]
        invocations=[0,0,0]

        def activation(module,x):
            assert x.is_mps and x.dtype==torch.float32 and not module.inplace
            invocations[k]+=1
            flat=x.contiguous().view(-1)
            if k==1:
                out=inline(flat)
            else:
                out=torch.empty_like(flat)
                n=flat.numel()
                vector106.choose[((n+127)//128,)](flat,out,n,128,True)
            assert out.is_mps and out.shape==flat.shape
            return out.view_as(x)

        for step in range(7):
            for j in range(3):
                k=(step+j)%3
                with patch.object(torch.nn.ReLU6,'forward',activation if k else original):
                    sync()
                    start=perf_counter()
                    logits=model(pixel_values=inputs).logits
                    sync()
                    trials[k].append(1000*(perf_counter()-start))
                    assert logits.is_mps and torch.isfinite(logits).all()
                    if not step and not k:
                        ref=logits.cpu()
                    assert torch.equal(logits.cpu(),ref)
        assert torch.nn.ReLU6.forward is original
        assert invocations==[0,sites*7,sites*7]
        return dict(mode=mode,fallback='0',device='mps',sites=sites,invocations=invocations,
                    exact=True,top5=ref[0].topk(5).indices.tolist(),hashes=lock,setup_s=setup,
                    logits_sha256=hashlib.sha256(ref.numpy().tobytes()).hexdigest(),
                    first=[t.pop(0) for t in trials],warm=trials,median=list(map(median,trials)),
                    calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    result=run(mode)
    print(mode,result['median'],result['sites'],result['calls'])
    (OUT/f'classify-{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
