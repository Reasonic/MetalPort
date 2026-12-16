"""Test-only registration exercising full pretrained inference with an incremental cache."""
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer, __version__
import metalport

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/round52'
BASE=ROOT/'.cache/ports/qwen'


@torch.inference_mode()
def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    with (BASE/'model.safetensors').open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    prev=json.loads((ROOT/'evidence/round22/results.json').read_bytes())
    assert digest==prev['attention']['flash-qwen-source']['sha256']['model.safetensors']
    sync=torch.mps.synchronize
    t=perf_counter()
    model=AutoModelForCausalLM.from_pretrained(BASE,dtype=torch.float32,local_files_only=True,
                                               attn_implementation='sdpa').eval().to('mps')
    assert all(p.is_mps for p in model.parameters())
    tokenizer=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    prompt=tokenizer('The first five prime numbers are',return_tensors='pt').input_ids.to('mps')
    sync()
    setup=perf_counter()-t
    paths=('sdpa','probe52')
    times={path:[] for path in paths}
    def generate(path):
        model.config._attn_implementation=path
        tokens=prompt
        cache=None
        logits=[]
        ids=[]
        sync()
        start=perf_counter()
        for i in range(8):
            res=model(input_ids=tokens,past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=res.past_key_values
            logits.append(res.logits[0,-1])
            tokens=res.logits[:,-1].argmax(-1,keepdim=True)
            ids.append(tokens)
        sync()
        times[path].append(1000*(perf_counter()-start))
        assert all(x.is_mps for x in logits+ids)
        assert cache.get_seq_length()==prompt.size(1)+7
        return torch.cat(ids,1).tolist()[0],torch.stack(logits).cpu()
    with metalport.enable('mps',root=HERE,placement=mode) as state:
        import caller52
        AttentionInterface.register('probe52',caller52.serve)
        refs={}
        for i in range(5):
            for path in (paths[::-1] if i%2 else paths):
                ids,y=generate(path)
                assert torch.isfinite(y).all()
                if not i:
                    refs[path]=(ids,y)
                assert ids==refs['sdpa'][0],ids
                torch.testing.assert_close(y,refs[path][1])
        a,b=[refs[path][1] for path in paths]
        err=float((a-b).norm()/a.norm())
        assert err<1e-4
        data=dict(sha256=digest,mode=mode,device='mps',fallback='0',transformers=__version__,
                  load_s=setup,prompt=prompt.tolist()[0],generated=ids,relative_l2=err,
                  first_ms={k:v[0] for k,v in times.items()},warm_ms={k:v[1:] for k,v in times.items()},
                  median_ms={k:median(v[1:]) for k,v in times.items()},calls=dict(state.counts))
        print(data['median_ms'],err,data['calls'])
        (OUT/('qwen-'+mode+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(sys.argv[1])
