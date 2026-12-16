"""Split Qwen once. Each inference worker opens just its own checkpoint."""
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
import tempfile
from time import perf_counter

import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file

import metalport
from metalport.sharding import PipelineStage
from validation.round100.pipeline import ROOT, WEIGHT, layout, stage_model, reject, open_group, start

OUT=ROOT/'outputs/round118'
BASE=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']


def digest(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def partition(folder):
    assert digest(WEIGHT)==BASE['sha256']
    keys=layout()
    hashes=[]
    folder.mkdir(exist_ok=False)
    with safe_open(str(WEIGHT),framework='pt',device='cpu') as f:
        for i,group in enumerate(keys):
            out=folder/f'{i}.safetensors'
            save_file({k:f.get_tensor(k) for k in group},str(out))
            hashes.append(digest(out))
    (folder/'manifest.json').write_text(json.dumps(dict(keys=keys,hashes=hashes,source=BASE['sha256'])))


@torch.no_grad()
def evaluate(folder,rank,mode,device,remote):
    data=json.loads((folder/'manifest.json').read_bytes())
    hashes=data['hashes']
    assert data['source']==BASE['sha256']
    def load(table):
        return PipelineStage(folder/f'{rank}.safetensors',data['keys'],device,shard_hashes=table)
    # An altered digest for an absent file must still cause a group-wide rejection.
    reject(lambda:load(hashes if rank else [hashes[0],'0'*64]))
    stage=load(hashes)
    assert set(stage.state)==set(data['keys'][rank]) and len(stage.state)==145
    model=stage_model(stage)
    prompt=torch.tensor([BASE['prompt']],device=stage.device)
    timings=[]
    for i in range(4):
        cache=None
        def forward(x):
            nonlocal cache
            output=model(inputs_embeds=x,past_key_values=cache,use_cache=True)
            cache=output.past_key_values
            return output.last_hidden_state
        current=prompt
        seq=[]
        scores=[]
        dist.barrier()
        t=perf_counter()
        for _ in range(8):
            x=None if rank else model.embed_tokens(current)
            result=stage.run(forward,x)
            if not rank:
                logits=torch.nn.functional.linear(result[:,-1],model.embed_tokens.weight)
                current=logits.argmax(-1,keepdim=True)
                seq.append(current)
                scores.append(logits)
        if device=='mps':
            torch.mps.synchronize()
        timings.append(1000*(perf_counter()-t))
        assert all(cache.get_seq_length(j)==prompt.size(1)+7 for j in range(12))
        assert all(x.device==stage.device for l in cache.layers for x in (l.keys,l.values))
        if not rank:
            ids=torch.cat(seq,1)[0].tolist()
            assert ids==BASE['generated']
            observed=torch.cat(scores).cpu()
            assert torch.isfinite(observed).all()
            if i:
                assert torch.equal(previous,observed)
            previous=observed
    x=None if rank else model.embed_tokens(prompt)
    reject(lambda:stage.run((lambda v:v[:,:,:1]) if rank else (lambda v:v),x))
    reject(lambda:stage.run(lambda v:v,x))
    return dict(rank=rank,mode=mode,device=device,remote_launch=remote,source=BASE['sha256'],
                keys=len(stage.state),shard=hashes[rank],times_ms=timings,median_ms=median(timings[1:]),
                tokens=ids if not rank else None,fallback='0',repeat=True,rejected=3)


def worker(rank,path,mode,folder,remote=False):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    torch.set_num_threads(2)
    if remote:
        assert int(os.environ['WORLD_SIZE'])==2 and int(os.environ['LOCAL_WORLD_SIZE'])==1
        dist.init_process_group('gloo',timeout=timedelta(seconds=90))
    else:
        open_group(rank,path,90)
    try:
        device='mps' if remote or not rank else 'cpu'
        with metalport.enable(device,root=Path(__file__).parent,placement=mode) as ctx:
            info=evaluate(folder,rank,mode,device,remote)
            info['calls']=dict(ctx.counts)
            print(mode,rank,device,info['median_ms'],flush=True)
            tag='external' if remote else 'local'
            (OUT/f'{tag}-{mode}-{rank}.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    if sys.argv[1]=='partition':
        partition(Path(sys.argv[2]))
    elif sys.argv[1]=='external':
        worker(int(os.environ['RANK']),None,sys.argv[2],Path(sys.argv[3]),True)
    else:
        with tempfile.TemporaryDirectory(dir=ROOT/'.cache/round118') as temp:
            local=Path(temp)/'stages'
            partition(local)
            start(worker,sys.argv[1],local)
