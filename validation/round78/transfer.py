"""Exercise actual multi-partition cached generation in every Qwen decoder layer."""
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
import metalport

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round78'
sys.path.insert(1,str(ROOT/'validation/round75'))
from generate import PageDecode,DEST,extract


class Crossing(PageDecode):
    def __init__(self,layer,ops):
        super().__init__(layer,ops)
        order=torch.randperm(65,generator=torch.Generator().manual_seed(873))
        self.table=order.int().view(1,-1).to('mps')
        self.slots=(8*order[:,None]+torch.arange(8)).reshape(-1).to('mps')
        self.keys=torch.empty((65,2,16,8,4),device='mps')
        self.values=torch.empty((65,2,64,8),device='mps')
        self.scratch=[(self.sums,self.peaks,self.tmp),
                      (torch.empty((1,14,2),device='mps'),torch.empty((1,14,2),device='mps'),
                       torch.empty((1,14,2,64),device='mps'))]

    def append(self,k,v):
        end=self.size+k.size(2)
        assert k.shape==v.shape==(1,2,end-self.size,64) and end<=520
        self.ops.reshape_and_cache(k[0].transpose(0,1).contiguous(),v[0].transpose(0,1).contiguous(),
                                   self.keys,self.values,self.slots[self.size:end],'auto',self.unit,self.unit)
        self.sums,self.peaks,self.tmp=self.scratch[int(end>512)]
        self.size=end


def run(mode):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0' and os.environ['HF_HUB_OFFLINE']=='1'
    digest=extract()
    sys.path.insert(0,str(DEST))
    path=ROOT/'.cache/ports/qwen'
    with (path/'model.safetensors').open('rb') as f:
        weight=hashlib.file_digest(f,'sha256').hexdigest()
    assert weight==json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']['sha256']
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    passage=''.join(f'In room {n} the team recorded {3*n+7} green tiles and {2*n} blue tiles.\n' for n in range(1,51))
    suffix=tokenizer.encode('\nQuestion: How many green tiles were recorded in room 12?\nAnswer:',add_special_tokens=False)
    ids=tokenizer.encode(passage,add_special_tokens=False)[:509-len(suffix)]+suffix
    assert len(ids)==509
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=DEST,placement=mode) as ctx:
        import partition75
        t=perf_counter()
        model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float32,
                                                  attn_implementation='sdpa').eval().to('mps')
        prompt=torch.tensor([ids],device='mps')
        blocks=model.model.layers
        original=[b.self_attn for b in blocks]
        tested=[Crossing(layer,partition75).eval() for layer in original]
        assert len(tested)==24
        sync()
        load=perf_counter()-t
        samples=[[],[]]
        errors=[0.,0.]
        for i in range(5):
            for j in (i%2,1-i%2):
                for b,layer in zip(blocks,(original,tested)[j]):
                    b.self_attn=layer
                x=prompt
                cache=None
                logits=[]
                sync()
                t=perf_counter()
                for _ in range(8):
                    result=model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1)
                    cache=result.past_key_values
                    logits.append(result.logits[0,-1])
                    x=result.logits[:,-1].argmax(-1,keepdim=True)
                sync()
                samples[j].append(1000*(perf_counter()-t))
                y=torch.stack(logits)
                assert y.is_mps
                y=y.cpu()
                if i==j==0:
                    gold=y
                assert torch.equal(y.argmax(-1),gold.argmax(-1))
                if j:
                    assert all(layer.size==516 for layer in tested)
                rel=float((y-gold).norm()/gold.norm())
                assert rel<1e-4,rel
                errors[j]=max(errors[j],rel)
                print(mode,i,j,samples[j][-1],rel,flush=True)
        assert ctx.counts['paged_cache/attention_v2']==840 and ctx.counts['paged_cache/write']==960
        assert ctx.counts['paged_cache/single_partition']==360 and ctx.counts['paged_cache/partition_metal']==840
        return dict(mode=mode,device='mps',fallback='0',tokens=gold.argmax(-1).tolist(),weights=weight,
                    sha256=digest,relative_l2=errors,load_s=load,first_ms=[s[0] for s in samples],prompt=ids,
                    warm_ms=[s[1:] for s in samples],median_ms=[median(s[1:]) for s in samples],calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    r=run(mode)
    print(mode,r['median_ms'],r['relative_l2'],r['tokens'],flush=True)
    (OUT/(mode+'.json')).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
