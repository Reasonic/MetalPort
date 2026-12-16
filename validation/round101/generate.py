"""Compare native, converted interleaved and direct half-split rotary on the same model."""
from pathlib import Path
import os,sys,json,hashlib
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
import metalport
from metalport.pair_rows import rotate_halves
from measure import SRC,OUT,ROOT

WEIGHT=ROOT/'.cache/ports/qwen/model.safetensors'


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen2 import modeling_qwen2 as lib
    base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
    with WEIGHT.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==base['sha256']
    assert hashlib.sha256(SRC.read_bytes()).hexdigest()=='263576853c98d5f164faba2bb22a45f69721ee2102a9338f677a548fab1ced5b'
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=SRC.parent,placement=mode) as ctx:
        t=perf_counter()
        import llama4_rope as api
        model=AutoModelForCausalLM.from_pretrained(WEIGHT.parent,local_files_only=True,
                dtype=torch.float32,attn_implementation='sdpa').eval().to('mps')
        prompt=torch.tensor([base['prompt']],device='mps')
        sync()
        setup=perf_counter()-t
        original=lib.apply_rotary_pos_emb
        phases=[]
        def converted(q,k,cos,sin):
            assert q.shape[0]==1
            d=q.size(-1)//2
            if len(phases)<8:
                phases.append((cos,sin))
            table=torch.stack((cos[0,:,:d],sin[0,:,:d]),-1)
            def pack(x):
                return x.transpose(1,2).unflatten(-1,(2,d)).transpose(-1,-2).contiguous().flatten(-2)
            def unpack(x):
                return x.unflatten(-1,(d,2)).transpose(-1,-2).flatten(-2).transpose(1,2)
            y=api.llama4_rope_forward(pack(q),pack(k),table)
            return tuple(map(unpack,y))
        trials=[[],[],[]]
        errors=[[],[],[]]
        cache_errors=[[],[],[]]
        for i in range(5):
            for j in range(3):
                idx=(i+j)%3
                fn=(original,converted,rotate_halves)[idx]
                with patch.object(lib,'apply_rotary_pos_emb',fn):
                    cache=None
                    x=prompt
                    ids=[]
                    logits=[]
                    sync()
                    t=perf_counter()
                    for _ in range(8):
                        output=model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1)
                        cache=output.past_key_values
                        logits.append(output.logits[0,-1])
                        x=output.logits[:,-1].argmax(-1,keepdim=True)
                        ids.append(x)
                    sync()
                    trials[idx].append(1000*(perf_counter()-t))
                    assert len(cache.layers)==24 and all(cache.get_seq_length(i)==prompt.size(1)+7 for i in range(24))
                    assert all(t.is_mps for t in ids+logits)
                    tokens=torch.cat(ids,1)[0].tolist()
                    assert tokens==base['generated']
                    scores=torch.stack(logits).cpu()
                    kv=torch.cat([v.flatten() for l in cache.layers for v in (l.keys,l.values)]).cpu()
                    if not i and not j:
                        reference=scores,kv
                    for out,ref,history in zip((scores,kv),reference,(errors,cache_errors)):
                        err=float((out-ref).norm()/ref.norm())
                        assert err<1e-4,(idx,err)
                        history[idx].append(err)
        assert all(torch.equal(half,other) for pair in phases for x in pair for half,other in [x.chunk(2,-1)])
        assert lib.apply_rotary_pos_emb is original
        calls=dict(ctx.counts)
        print(mode,list(map(lambda v:median(v[1:]),trials)),list(map(max,errors)),list(map(max,cache_errors)))
        return dict(mode=mode,device='mps',fallback='0',setup=setup,tokens=tokens,sha256=base['sha256'],
                    first=[s.pop(0) for s in trials],warm=trials,median=list(map(median,trials)),
                    logits=errors,kv=cache_errors,calls=calls)


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'qwen-{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
