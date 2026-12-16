"""Pretrained Qwen transfer with one gated layer partitioned over CPU and MPS."""
import hashlib
import json
import os
from statistics import median
import sys
from time import perf_counter

import torch
import torch.distributed as dist
import metalport
from metalport.runtime import Unsupported
from measure import HERE,OUT,WEIGHT,NAMES,ROOT
from probe import start,open_group


class Partition(torch.nn.Module):
    def __init__(self, shard):
        super().__init__()
        self.shard=shard

    def forward(self,x):
        return self.shard(x.flatten(0,1)).view_as(x)


def run_model(shard,mode):
    from transformers import AutoModelForCausalLM
    base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
    with WEIGHT.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==base['sha256']
    sync=torch.mps.synchronize
    t=perf_counter()
    model=AutoModelForCausalLM.from_pretrained(WEIGHT.parent,local_files_only=True,dtype=torch.float32,
                                               attn_implementation='sdpa').eval().to('mps')
    layer=model.model.layers[0]
    full=layer.mlp
    split=Partition(shard)
    prompt=torch.tensor([base['prompt']],device='mps')
    sync()
    load_s=perf_counter()-t
    timings=[[],[]]
    errors=[]
    for i in range(4):
        for j in (i%2,1-i%2):
            layer.mlp=split if j else full
            cache=None
            ids=[]
            logits=[]
            x=prompt
            sync()
            t=perf_counter()
            for step in range(8):
                output=model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1)
                cache=output.past_key_values
                logits.append(output.logits[0,-1])
                x=output.logits[:,-1].argmax(-1,keepdim=True)
                ids.append(x)
            sync()
            timings[j].append(1000*(perf_counter()-t))
            assert all(x.is_mps for x in ids+logits)
            tokens=torch.cat(ids,1)[0].tolist()
            assert tokens==base['generated']
            y=torch.stack(logits).cpu()
            if not i and not j:
                gold=y
            rel=float((y-gold).norm()/gold.norm())
            assert rel<1e-4
            errors.append(rel)
    return dict(mode=mode,device='mps',fallback='0',tokens=tokens,sha256=base['sha256'],
                relative_l2=max(errors),model_load_s=load_s,first_ms=[t[0] for t in timings],
                warm_ms=[t[1:] for t in timings],median_ms=[median(t[1:]) for t in timings])


def worker(rank,path,mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    torch.set_num_threads(2)
    open_group(rank,path)
    try:
        with metalport.enable('mps' if rank==0 else 'cpu',root=HERE,placement=mode) as state:
            import caller59
            shard=caller59.load(WEIGHT,NAMES)
            if rank:
                for _ in range(32):
                    shard()
            else:
                record=run_model(shard,mode)
                record['calls']=dict(state.counts)
                print(mode,record['median_ms'],record['relative_l2'],record['tokens'],flush=True)
                (OUT/f'generate-{mode}.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
            assert state.counts['sharding/gloo_all_reduce']==32
            dist.barrier()
    finally:
        dist.destroy_process_group()
    try:
        shard()
    except Unsupported:
        return
    raise AssertionError('stale group accepted')


if __name__=='__main__':
    start(worker,sys.argv[1])
