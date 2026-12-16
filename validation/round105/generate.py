"""Transfer the unedited GPU MODE matrix square into Qwen2 RMSNorm for this experiment."""
import hashlib
import json
import os
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

import torch
import metalport
from measure import HERE,ROOT,OUT

WEIGHT=ROOT/'.cache/ports/qwen/model.safetensors'


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen2 import modeling_qwen2 as lib
    base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
    with WEIGHT.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==base['sha256']
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=HERE,placement=mode) as ctx:
        import load_inline as example
        t=perf_counter()
        model=AutoModelForCausalLM.from_pretrained(WEIGHT.parent,local_files_only=True,
                        dtype=torch.float32,attn_implementation='sdpa').eval().to('mps')
        prompt=torch.tensor([base['prompt']],device='mps')
        original=lib.Qwen2RMSNorm.forward
        square=example.square_matrix_extension.square_matrix
        sync()
        setup=perf_counter()-t

        def rms(module,hidden_states):
            assert hidden_states.is_mps and hidden_states.dtype==torch.float32
            packed=hidden_states.reshape(-1,hidden_states.shape[-1]).contiguous()
            squared=square(packed).view_as(hidden_states)
            assert squared.is_mps and squared.dtype==hidden_states.dtype
            variance=squared.mean(-1,keepdim=True)
            return module.weight*(hidden_states*torch.rsqrt(variance+module.variance_epsilon))

        trials=[[],[]]
        errors=[]
        for step in range(5):
            for j in (step%2,1-step%2):
                with patch.object(lib.Qwen2RMSNorm,'forward',rms if j else original):
                    sync()
                    t=perf_counter()
                    x=prompt
                    ids=[]
                    scores=[]
                    cache=None
                    for _ in range(8):
                        output=model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1)
                        cache=output.past_key_values
                        x=output.logits[:,-1].argmax(-1,keepdim=True)
                        ids.append(x)
                        scores.append(output.logits[0,-1])
                    sync()
                    trials[j].append(1000*(perf_counter()-t))
                    assert torch.cat(ids,1)[0].tolist()==base['generated']
                    assert all(cache.get_seq_length(i)==prompt.size(1)+7 for i in range(24))
                    assert all(t.is_mps for t in ids+scores)
                    actual=(torch.stack(scores).cpu(),torch.cat([v.flatten() for l in cache.layers
                                                               for v in (l.keys,l.values)]).cpu())
                    if not j and not step:
                        ref=actual
                    if j:
                        error=[float((y-x).norm()/x.norm()) for x,y in zip(ref,actual)]
                        assert max(error)<1e-4,error
                        errors.append(error)
        assert lib.Qwen2RMSNorm.forward is original
        print(mode,[median(t[1:]) for t in trials],errors[-1],dict(ctx.counts))
        return dict(mode=mode,device='mps',fallback='0',setup=setup,first=[s.pop(0) for s in trials],
                    warm=trials,median=list(map(median,trials)),errors=errors,tokens=base['generated'],
                    sha256=base['sha256'],calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'qwen-{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
