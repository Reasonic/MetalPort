"""Time public KV-cache calls against a separate checkout or wheel."""
from pathlib import Path
import json
from statistics import median
from time import perf_counter
import sys
import torch
import metalport
from metalport.compiler import use_compiler
from metalport.runtime import session
from metalport.attention import flash_attn_with_kvcache
from warp import OUT


@torch.inference_mode()
def main(mode):
    assert mode in ('before','after','wheel')
    folder=Path('.cache/round123')
    root={'before':folder/'before','wheel':folder/'unpacked','after':Path('.')}[mode]
    assert Path(metalport.__file__).resolve().parent == (root/'metalport').resolve()
    gen=torch.Generator().manual_seed(712)
    rows=[]
    with use_compiler(),session('mps') as calls:
        for n,added in ((0,5),(251,0),(254,5),(4094,5),(16382,5),(32768,0)):
            pages=(n+added+255)//256
            live=torch.randperm(pages,generator=gen).int()[None]
            def make(*shape):
                return torch.randn(shape,generator=gen).half().to('mps')
            q=make(1,3,8,64)
            kc,vc=[make(pages+1,256,2,64)[1:] for _ in range(2)]
            k,v=(make(1,added,2,64),make(1,added,2,64)) if added else (None,None)
            angles=torch.randn(n+5,16,generator=gen)
            cs=(angles.cos().to('mps'),angles.sin().to('mps')) if added else (None,None)
            opts=dict(cache_seqlens=n,causal=True,block_table=live.to('mps'),return_softmax_lse=True,
                      alibi_slopes=torch.linspace(.0001,.007,8).to('mps'),softcap=4.)
            samples=[]
            for j in range(12):
                torch.mps.synchronize()
                start=perf_counter()
                out,lse=flash_attn_with_kvcache(q,kc,vc,k,v,*cs,**opts)
                torch.mps.synchronize()
                if j>=2:
                    samples.append((perf_counter()-start)*1e3)
            values=[t.cpu() for t in (out,lse,kc,vc)]
            path=folder/f'pages{n}.pt'
            if mode=='before':
                torch.save(values,path)
            else:
                gold=torch.load(path,weights_only=True,map_location='cpu')
                for a,b in zip(values,gold,strict=True):
                    assert torch.equal(a,b),(n,float((a.float()-b.float()).abs().max()))
            print(mode,n,median(samples),flush=True)
            rows.append(dict(n=n,added=added,ms=samples,median=median(samples),
                             compared=mode!='before',old_kv_bytes=n*2*64*2*2))
        print(calls)
        if mode!='before':
            assert calls['compiler/physical_cache']==72
        (OUT/('pages-'+mode+'.json')).write_text(json.dumps(dict(rows=rows,calls=calls),indent=2)+'\n')


if __name__=='__main__':
    main(sys.argv[1])
