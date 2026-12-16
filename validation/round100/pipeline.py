"""Load one exclusive half of Qwen per rank, including all KV and attention layers."""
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
from safetensors import safe_open
import metalport
from metalport.runtime import Unsupported
from validation.round95.probe import ROOT,open_group,start

HERE=Path(__file__).parent.resolve()
sys.path.insert(0,str(HERE))
sys.path.append(str(ROOT/'validation/round95'))
from validation.round95.generate import WEIGHT,compute,reject

OUT=ROOT/'outputs/round100'


def layout():
    with safe_open(str(WEIGHT),framework='pt',device='cpu') as f:
        keys=[[],[]]
        for key in f.keys():
            if key.startswith('model.layers.'):
                owner=int(key.split('.')[2])//12
            else:
                owner={'model.embed_tokens.weight':0,'model.norm.weight':1}[key]
            keys[owner].append(key)
        assert list(map(len,keys))==[145,145]
        return keys


def stage_model(stage):
    from transformers import AutoConfig,AutoModel
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
    cfg=AutoConfig.from_pretrained(WEIGHT.parent,local_files_only=True)
    assert cfg.num_hidden_layers==24 and cfg.tie_word_embeddings and set(cfg.layer_types)=={'full_attention'}
    cfg.num_hidden_layers=12
    cfg.layer_types=cfg.layer_types[:12]
    with torch.device('meta'):
        model=AutoModel.from_config(cfg,attn_implementation='sdpa').eval()
    if stage.rank:
        model.embed_tokens=None
    else:
        model.norm=torch.nn.Identity()
    model.rotary_emb=Qwen2RotaryEmbedding(cfg,device='cpu').to(stage.device)
    state={}
    for name,value in stage.state.items():
        local=name.removeprefix('model.')
        if local.startswith('layers.'):
            _,index,suffix=local.split('.',2)
            local=f'layers.{int(index)-stage.rank*12}.{suffix}'
        state[local]=value
    model.load_state_dict(state,strict=True,assign=True)
    assert all(t.device==stage.device for t in list(model.parameters())+list(model.buffers()))
    return model


def split(rank,base,ref,path):
    import caller100
    sync=torch.mps.synchronize if not rank else lambda:None
    groups=layout()
    wrong=[list(g) for g in groups]
    wrong[0][0],wrong[1][0]=wrong[1][0],wrong[0][0]
    reject(lambda:caller100.load(WEIGHT,groups if rank else wrong))
    gc.collect()
    if not rank:
        torch.mps.empty_cache()
    t=perf_counter()
    stage=caller100.load(WEIGHT,groups)
    model=stage_model(stage)
    prompt=torch.tensor([base['prompt']],device=stage.device)
    sync()
    dist.barrier()
    setup=perf_counter()-t
    info=dict(allocated=None if rank else torch.mps.current_allocated_memory(),load_s=setup,
              keys=len(stage.state),parameter_bytes=sum(t.numel()*t.element_size() for t in stage.state.values()))
    timings=[]
    for trial in range(4):
        cache=None
        tokens=[]
        logits=[]
        current=prompt
        def forward(x):
            nonlocal cache
            out=model(inputs_embeds=x,past_key_values=cache,use_cache=True)
            cache=out.past_key_values
            return out.last_hidden_state
        sync()
        dist.barrier()
        t=perf_counter()
        for _ in range(8):
            x=None if rank else model.embed_tokens(current)
            result=stage.run(forward,x)
            assert result.device==stage.device
            if not rank:
                y=torch.nn.functional.linear(result[:,-1],model.embed_tokens.weight)
                current=y.argmax(-1,keepdim=True)
                tokens.append(current)
                logits.append(y[0])
        sync()
        timings.append(1000*(perf_counter()-t))
        length=prompt.shape[1]+7
        assert all(cache.get_seq_length(i)==length for i in range(12))
        assert all(t.device==stage.device for l in cache.layers for t in (l.keys,l.values))
        if not rank:
            ids=torch.cat(tokens,1)[0].tolist()
            assert ids==base['generated'],ids
            y=torch.stack(logits).cpu()
            error=float((y-ref).norm()/ref.norm())
            assert error<1e-4,error
            if trial:
                assert torch.equal(y,previous)
            previous=y
            info.update(tokens=ids,relative_l2=error)
    info.update(first_ms=timings[0],warm_ms=timings[1:],median_ms=median(timings[1:]),cache=length)
    # A stage returning the wrong shape must abort all participants.
    x=None if rank else model.embed_tokens(prompt)
    reject(lambda:stage.run((lambda v:v[:,:,:1]) if rank else (lambda v:v),x))
    reject(lambda:stage.run(lambda v:v,x))
    return info


def worker(rank,path,mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    torch.set_num_threads(2)
    open_group(rank,path,80)
    base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
    info=dict(rank=rank,mode=mode,device='cpu' if rank else 'mps',fallback='0')
    ref=None
    try:
        with metalport.enable(info['device'],root=HERE,placement=mode) as ctx:
            if not rank:
                with WEIGHT.open('rb') as f:
                    assert hashlib.file_digest(f,'sha256').hexdigest()==base['sha256']
                info['native'],ref=compute(base)
                gc.collect()
                torch.mps.synchronize()
                torch.mps.empty_cache()
            dist.barrier()
            info['stage']=split(rank,base,ref,path)
            info['calls']=dict(ctx.counts)
            assert ctx.counts['sharding/pipeline_step']==32
            if not rank:
                assert info['stage']['allocated']<info['native']['allocated']
                print(mode,info['native'],info['stage'],flush=True)
            dist.barrier()
    finally:
        dist.destroy_process_group()
    (OUT/f'pipeline-{mode}-{rank}.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    start(worker,sys.argv[1])
