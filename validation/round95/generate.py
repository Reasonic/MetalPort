"""Partition every gated feed-forward block over two heterogeneous Gloo ranks."""
import gc
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
import torch.distributed as dist
import metalport
from metalport.runtime import Unsupported
from probe import start,open_group,ROOT

HERE=Path(__file__).resolve().parent
OUT=ROOT/'outputs/round95'
WEIGHT=ROOT/'.cache/ports/qwen/model.safetensors'
LAYERS=[tuple(f'model.layers.{i}.mlp.{key}_proj.weight' for key in ('gate','up','down'))
        for i in range(json.loads(WEIGHT.with_name('config.json').read_bytes())['num_hidden_layers'])]


class Partition(torch.nn.Module):
    def __init__(self, shard):
        super().__init__()
        self.shard=shard

    def forward(self,x):
        return self.shard(x.flatten(0,1)).view_as(x)


def compute(base,shards=None):
    from transformers import AutoModelForCausalLM
    sync=torch.mps.synchronize
    t=perf_counter()
    model=AutoModelForCausalLM.from_pretrained(WEIGHT.parent,local_files_only=True,
                dtype=torch.float32,attn_implementation='sdpa').eval()
    if shards:
        for layer,shard in zip(model.model.layers,shards,strict=True):
            layer.mlp=Partition(shard).eval()
        assert not any('.mlp.' in name for name,_ in model.named_parameters())
    model.to('mps')
    prompt=torch.tensor([base['prompt']],device='mps')
    sync()
    load_s=perf_counter()-t
    memory=torch.mps.current_allocated_memory()
    timings=[]
    for trial in range(4):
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
        timings.append(1000*(perf_counter()-t))
        assert all(x.is_mps for x in ids+logits) and cache.get_seq_length()==prompt.size(1)+7
        tokens=torch.cat(ids,1)[0].tolist()
        assert tokens==base['generated']
        y=torch.stack(logits).cpu()
        assert torch.isfinite(y).all()
        if trial==0:
            ref=y
        torch.testing.assert_close(y,ref)
    return dict(load_s=load_s,allocated=memory,tokens=tokens,first_ms=timings[0],
                warm_ms=timings[1:],median_ms=median(timings[1:])),ref


def reject(action):
    try:
        action()
    except Unsupported:
        return
    raise AssertionError('invalid collective accepted')


def worker(rank,path,mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    torch.set_num_threads(2)
    open_group(rank,path,60)
    try:
        with metalport.enable('cpu' if rank else 'mps',root=HERE,placement=mode) as ctx:
            import caller95
            base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
            if not rank:
                with WEIGHT.open('rb') as f:
                    assert hashlib.file_digest(f,'sha256').hexdigest()==base['sha256']
                native,ref=compute(base)
                gc.collect()
                torch.mps.synchronize()
                torch.mps.empty_cache()
            dist.barrier()
            reject(lambda:caller95.load(WEIGHT,LAYERS[:2] if rank else LAYERS[:2][::-1]))
            reject(lambda:caller95.load(WEIGHT,LAYERS[:1] if rank else LAYERS[:2]))
            reject(lambda:caller95.load(WEIGHT if rank else WEIGHT.with_suffix('.missing'),LAYERS[:1]))
            t=perf_counter()
            parts=caller95.load(WEIGHT,LAYERS)
            if not rank:
                torch.mps.synchronize()
            dist.barrier()
            setup=perf_counter()-t
            assert len(parts)==len(LAYERS)
            assert all(p.device.type==('cpu' if rank else 'mps') for p in parts)
            reject(lambda:parts[1]() if rank else parts[0](torch.zeros((1,parts[0].hidden),device='mps')))
            if rank:
                for _ in range(32):
                    for part in parts:
                        part()
            else:
                split,y=compute(base,parts)
                error=float((y-ref).norm()/ref.norm())
                assert error<1e-4 and split['allocated']<native['allocated']
            assert ctx.counts['sharding/gloo_all_reduce']==32*len(parts)
            dist.barrier()
    finally:
        dist.destroy_process_group()
    reject(lambda:parts[0]())
    record=dict(mode=mode,rank=rank,device=parts[0].device.type,fallback='0',layers=len(parts),
                intervals=[p.interval for p in parts],load_s=setup,rejected=5,calls=dict(ctx.counts))
    if not rank:
        record.update(native=native,split=split,relative_l2=error,sha256=base['sha256'])
        print(mode,native,split,error,flush=True)
    (OUT/f'{mode}-{rank}.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    start(worker,sys.argv[1])
