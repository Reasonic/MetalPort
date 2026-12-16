"""Compare packed checkpoint rows with GGUF and original FP32 projections."""
import os
import sys
import json
import hashlib
from statistics import median
from time import perf_counter
from pathlib import Path

import torch
import gguf
import numpy as np
import diffusers
from diffusers.quantizers.gguf.utils import dequantize_gguf_tensor,GGUFParameter
import metalport
from fetch import ROOT,DEST,OUT


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0' and diffusers.__version__=='0.35.2'
    if mode=='before':
        assert Path(metalport.__file__).resolve().parent==DEST/'before/metalport'
    src=Path(__file__).resolve().parent
    manifest=json.loads((OUT/'manifest.json').read_bytes())
    rows=[]
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=src,placement='source' if mode=='before' else mode) as ctx:
        import backend
        gen=torch.Generator().manual_seed(84)
        x=torch.randn((17,2048),generator=gen)
        for tag,entry in manifest.items():
            typ=gguf.GGMLQuantizationType(entry['kind'])
            for ext,key in (('.ggufpart','packed'),('.raw','reference')):
                path=DEST/(tag+ext)
                assert hashlib.sha256(path.read_bytes()).hexdigest()==entry[key]['sha256']
            b=np.fromfile(DEST/(tag+'.ggufpart'),dtype=np.uint8).reshape(64,-1)
            ref=torch.from_numpy(np.fromfile(DEST/(tag+'.raw'),dtype=np.float32).reshape(64,-1))
            standalone=torch.from_numpy(gguf.quants.dequantize(b,typ))
            weight=GGUFParameter(torch.from_numpy(b).to('mps'),quant_type=typ)
            host=dequantize_gguf_tensor(GGUFParameter(torch.from_numpy(b),quant_type=typ))
            assert host.dtype==torch.float16
            samples=[[],[]]
            for i in range(10):
                for j in (i%2,1-i%2):
                    sync()
                    t=perf_counter()
                    y=(dequantize_gguf_tensor,backend.unpack)[j](weight)
                    sync()
                    samples[j].append(1000*(perf_counter()-t))
                    assert y.is_mps and y.dtype==host.dtype
                    assert torch.equal(y.cpu(),host),(tag,j,float((y.cpu()-host).abs().max()))
            output=backend.project(x,weight)
            control=torch.nn.functional.linear(x.to('mps'),host.float().to('mps'))
            assert output.is_mps and torch.equal(output,control)
            def relative(a,b):
                return float((a-b).norm()/b.norm())
            row=dict(tag=tag,kind=typ.name,exact=True,vs_gguf=relative(host.float(),standalone),
                     vs_original=relative(standalone,ref),projection_vs_original=relative(output.cpu(),x@ref.t()),
                     first_ms=[s[0] for s in samples],warm_ms=[s[1:] for s in samples],
                     median_ms=[median(s[1:]) for s in samples])
            rows.append(row)
            print(mode,tag,row['median_ms'],row['vs_gguf'],row['vs_original'],flush=True)
        return dict(mode=mode,device='mps',fallback='0',rows=rows,calls=dict(ctx.counts),files=manifest)


if __name__=='__main__':
    mode=sys.argv[1]
    r=run(mode)
    (OUT/(mode+'.json')).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
