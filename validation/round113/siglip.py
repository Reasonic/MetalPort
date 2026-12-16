"""Verify both validated exports in the text and vision towers of pretrained SigLIP."""
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import os
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

from PIL import Image
import torch
import metalport
from measure import ROOT,HERE,OUT,OTHER

FOLDER=ROOT/'.cache/ports/siglip'


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    from transformers import AutoProcessor,SiglipModel
    from transformers.activations import GELUTanh
    lock=json.loads((ROOT/'ports.lock.json').read_bytes())['siglip']['files']
    for key,meta in lock.items():
        file=FOLDER/key
        h=hashlib.new(meta['hash'])
        if meta['hash']=='sha1':
            h.update(f"blob {file.stat().st_size}\0".encode())
        with file.open('rb') as f:
            for chunk in iter(lambda:f.read(2**20),b''):
                h.update(chunk)
        assert h.hexdigest()==meta['digest'],key
    photos=[FOLDER.parent/k for k in ('sailboat.png','cats.png')]
    prompts=['a photo of cats','a photo of a sailboat','a photo of a train']
    sync=torch.mps.synchronize
    start=perf_counter()
    proc=AutoProcessor.from_pretrained(FOLDER,local_files_only=True,use_fast=False)
    model=SiglipModel.from_pretrained(FOLDER,local_files_only=True,attn_implementation='sdpa').eval().to('mps')
    inputs=proc(images=[Image.open(p).convert('RGB') for p in photos],text=prompts,
                padding='max_length',return_tensors='pt').to('mps')
    assert all(p.is_mps for p in model.parameters())
    sites=sum(isinstance(m,GELUTanh) for m in model.modules())
    assert sites==25,sites
    sync()
    setup=perf_counter()-start
    trials=[[],[],[]]
    errors=[[],[]]
    original=GELUTanh.forward
    counts=Counter()
    def activation(module,x):
        assert x.is_mps and x.dtype==torch.float32
        src=x.contiguous()
        if i==1:
            return op.my_gelu(src)
        return op.my_gelu_out(torch.empty_like(src),src)

    with torch.inference_mode():
        for step in range(5):
            for j in range(3):
                i=(step+j)%3
                with metalport.enable('mps',root=HERE,placement=mode) if i else nullcontext() as ctx:
                    if i:
                        from model_new_ex_fuse_gelu import fused_gelu as op
                    with patch.object(GELUTanh,'forward',activation) if i else nullcontext():
                        assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
                        sync()
                        start=perf_counter()
                        result=model(**inputs)
                        sync()
                        trials[i].append(1000*(perf_counter()-start))
                    if i:
                        counts.update(ctx.counts)
                tensors=(result.logits_per_image,result.image_embeds,result.text_embeds)
                assert all(t.is_mps and torch.isfinite(t).all() for t in tensors)
                current=[t.cpu() for t in tensors]
                if not i and not step:
                    ref=current
                    order=ref[0].argsort(-1,descending=True)
                    assert order[:,0].tolist()==[1,0]
                assert torch.equal(current[0].argsort(-1,descending=True),order)
                if i:
                    err=[float((x-y).norm()/y.norm()) for x,y in zip(current,ref)]
                    assert max(err)<1e-4,err
                    errors[i-1].append(err)
    assert GELUTanh.forward is original
    return dict(mode=mode,device='mps',fallback='0',sites=sites,setup_s=setup,calls=dict(counts),
                first=[v.pop(0) for v in trials],warm=trials,median=list(map(median,trials)),errors=errors,
                ranking=order.tolist(),prompts=prompts,photos=[hashlib.sha256(p.read_bytes()).hexdigest() for p in photos],
                weights=lock['model.safetensors']['digest'],sha256=OTHER)


if __name__=='__main__':
    mode=sys.argv[1]
    r=run(mode)
    print(mode,r['median'],r['ranking'],r['calls'])
    (OUT/f'siglip-{mode}.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
