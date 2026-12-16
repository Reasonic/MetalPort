"""Materialize one block at a time. Run the unmodified Diffusers dual-stream layer."""
from pathlib import Path
import os
import json
import hashlib
from statistics import median
import sys
from time import perf_counter
import numpy as np
import torch
import gguf
import diffusers
from diffusers.quantizers.gguf.utils import GGUFParameter,dequantize_gguf_tensor
from diffusers.models.transformers.transformer_hunyuan_video15 import (
    HunyuanVideo15TransformerBlock as Block,HunyuanVideo15RotaryPosEmbed as Rope)
import metalport
from weights import ROOT,OUT,DEST,block,targets


def digest(t):
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


def error(t,ref):
    assert torch.isfinite(t).all() and torch.isfinite(ref).all()
    return float((t-ref).norm()/ref.norm().clamp_min(1e-12))


def checked(file,info):
    assert file.stat().st_size==info['length']
    assert hashlib.sha256(file.read_bytes()).hexdigest()==info['sha256']


def model(weights):
    with torch.device('meta'):
        result=Block(16,128,4.)
    result.load_state_dict(weights,strict=True,assign=True)
    return result.eval()


def tensors(manifest):
    pos,size,entries=block()
    file=DEST/'block.bin'
    checked(file,manifest['packed'])
    assert pos==manifest['packed']['offset'] and size==file.stat().st_size
    for key,shape,kind,start,length in entries:
        raw=np.fromfile(file,dtype=np.float16 if kind==1 else np.uint8,
                        count=length//(2 if kind==1 else 1),offset=start)
        if kind==1:
            weight=torch.from_numpy(raw.reshape(shape))
        else:
            weight=GGUFParameter(torch.from_numpy(raw.reshape(shape[0],-1)),
                                 quant_type=gguf.GGMLQuantizationType(kind))
        yield key,shape,kind,weight


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0' and diffusers.__version__=='0.37.1'
    old=mode=='before'
    assert Path(metalport.__file__).resolve().parent==(DEST/'before' if old else ROOT)/'metalport'
    manifest=json.loads((OUT/'manifest.json').read_bytes())
    sync=torch.mps.synchronize
    torch.set_num_threads(4)
    src=Path(__file__).resolve().parent
    with metalport.enable('mps',root=src,placement='source' if old else mode) as ctx:
        import backend
        cpu={}
        gpu={}
        rows=[]
        for key,shape,kind,weight in tensors(manifest):
            if kind==1:
                if old:
                    continue
                ref=weight
                result=ref.to('mps')
                first=warm=None
            else:
                w=GGUFParameter(weight.as_tensor().to('mps'),quant_type=weight.quant_type)
                if old:
                    assert backend.materialize(w).is_mps
                    sync()
                    assert not any(k.startswith('gguf/') for k in ctx.counts)
                    return dict(version=diffusers.__version__,route='stock',key=key)
                ref=dequantize_gguf_tensor(weight)
                samples=[[],[]]
                for k in range(6):
                    for j in (k%2,1-k%2):
                        sync()
                        t=perf_counter()
                        v=(dequantize_gguf_tensor,backend.materialize)[j](w)
                        sync()
                        samples[j].append(1000*(perf_counter()-t))
                        assert v.is_mps and v.dtype==torch.float16 and torch.equal(v.cpu(),ref),key
                        if j:
                            result=v
                first=[s[0] for s in samples]
                warm=[s[1:] for s in samples]
            assert tuple(ref.shape)==shape
            names=targets(key)
            errors=[]
            for name,h,d in zip(names,ref.chunk(len(names)),result.chunk(len(names))):
                assert name not in cpu
                file=DEST/(name+'.raw')
                checked(file,manifest['samples'][name])
                sample=torch.from_numpy(np.fromfile(file,dtype=np.float32))
                diff=error(h.flatten()[:len(sample)].float(),sample)
                assert diff<.25,(name,diff)
                errors.append(diff)
                cpu[name]=h
                gpu[name]=d
            rows.append(dict(key=key,targets=names,relative_errors=errors,kind=kind,shape=shape,
                             first_ms=first,warm_ms=warm,sha256=digest(result)))
            print(key,errors,flush=True)
        assert len(cpu)==len(gpu)==32
        assert all(x.device.type=='mps' for x in gpu.values())
        control=model({k:v.to('mps') for k,v in cpu.items()})
        converted=model(gpu)
        check=model({k:v.float() for k,v in cpu.items()})
        gen=torch.Generator().manual_seed(87)
        cases=[]
        for frames,height,width,tokens in [(1,4,5,7),(2,8,8,17),(3,12,16,32)]:
            def rand(*size):
                return torch.randn(size,generator=gen).half()
            seq=frames*height*width
            items=(rand(1,seq,2048),rand(1,tokens,2048),rand(1,2048),torch.arange(tokens)[None,:]<tokens-2)
            rope=Rope(1,1,[16,56,56])(torch.empty(1,1,frames,height,width))
            ref=check(*(v.float() for v in items[:3]),attention_mask=items[3],freqs_cis=rope)
            inputs=tuple(v.to('mps') for v in items)
            freq=tuple(v.to('mps') for v in rope)
            samples=[[],[]]
            hashes=None
            for k in range(8):
                for j in (k%2,1-k%2):
                    sync()
                    t=perf_counter()
                    output=backend.forward(converted,*inputs,freq) if j else control(*inputs[:3],attention_mask=inputs[3],freqs_cis=freq)
                    sync()
                    samples[j].append(1000*(perf_counter()-t))
                    assert all(v.is_mps and v.dtype==torch.float16 for v in output)
                    actual=[digest(v) for v in output]
                    if hashes is None:
                        hashes=actual
                        difference=[error(v.cpu().float(),r) for v,r in zip(output,ref)]
                        assert max(difference)<.02,difference
                    assert actual==hashes
            cases.append(dict(grid=[frames,height,width],text_tokens=tokens,sha256=hashes,vs_cpu_fp32=difference,
                              first_ms=[s[0] for s in samples],warm_ms=[s[1:] for s in samples],
                              median_ms=[median(s[1:]) for s in samples]))
            print(mode,cases[-1]['median_ms'],difference,flush=True)
        return dict(mode=mode,device='mps',fallback='0',version=diffusers.__version__,gguf_files=rows,
                    cases=cases,calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/(mode+'.json')).write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
