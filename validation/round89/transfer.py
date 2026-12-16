"""Held-out streaming validation, moving one Qwen layer at a time from safetensors."""
import gc
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM,AutoTokenizer
import metalport
from metalport.streaming import stream_blocks
from fetch import ROOT,OUT

HERE=Path(__file__).resolve().parent


def forward(model,x):
    cache=None
    logits=[]
    for _ in range(4):
        result=model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache=result.past_key_values
        logits.append(result.logits[0,-1])
        x=result.logits[:,-1].argmax(-1,keepdim=True)
    return torch.stack(logits)


@torch.inference_mode()
def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    torch.set_num_threads(4)
    folder=ROOT/'.cache/ports/qwen'
    file=folder/'model.safetensors'
    with file.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    assert digest==json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']['sha256']
    tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    prompt=tokenizer('The capital of France is',return_tensors='pt').input_ids.to('mps')
    model=AutoModelForCausalLM.from_pretrained(folder,local_files_only=True,dtype=torch.float32,
                                             attn_implementation='sdpa').eval().to('mps')
    blocks=model.model.layers
    assert len(blocks)==24
    sync=torch.mps.synchronize
    sync()
    samples=[]
    for i in range(4):
        start=perf_counter()
        actual=forward(model,prompt)
        sync()
        samples.append(1000*(perf_counter()-start))
        if i==0:
            expected=actual.cpu()
        assert actual.is_mps and torch.equal(actual.cpu(),expected)
    baseline=torch.mps.current_allocated_memory()
    blocks.to_empty(device='meta')
    gc.collect()
    sync()
    torch.mps.empty_cache()
    before=torch.mps.current_allocated_memory()
    assert before<baseline
    with safe_open(file,framework='pt',device='cpu') as weights, metalport.enable('mps',root=HERE,placement=mode) as ctx:
        import backend89
        seen=[]
        warm=[]
        peak=[]
        def materialize(i):
            assert len(seen)%24==i
            seen.append(i)
            prefix=f'model.layers.{i}.'
            state={k:backend89.place(weights.get_tensor(prefix+k).float()) for k in blocks[i].state_dict()}
            peak.append(torch.mps.current_allocated_memory())
            return state
        with stream_blocks(blocks,materialize,device='mps'):
            for _ in range(4):
                sync()
                start=perf_counter()
                actual=forward(model,prompt)
                sync()
                warm.append(1000*(perf_counter()-start))
                assert actual.is_mps and torch.equal(actual.cpu(),expected)
                assert all(p.is_meta for p in blocks.parameters())
        assert seen==list(range(24))*16
        assert max(peak)<baseline
        print(mode,median(samples[1:]),median(warm[1:]),baseline,before,max(peak),flush=True)
        return dict(mode=mode,device='mps',fallback='0',checkpoint=digest,loads=len(seen),
                    resident_ms=samples,streamed_ms=warm,logits_sha256=hashlib.sha256(expected.numpy().tobytes()).hexdigest(),
                    tokens=expected.argmax(-1).tolist(),resident_allocated=baseline,idle_allocated=before,
                    max_loader_allocated=max(peak),calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/('transfer-'+mode+'.json')).write_text(json.dumps(run(mode),indent=2)+'\n')
