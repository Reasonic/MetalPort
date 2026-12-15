"""Metal prefill and incremental generation for the pretrained Mamba-130M model."""
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]="0"
os.environ["HF_HUB_OFFLINE"]="1"
import argparse
import json
from pathlib import Path
from time import perf_counter
from statistics import median

import torch
from transformers import AutoTokenizer, MambaForCausalLM
from metalport.recurrent import gated_scan, causal_depthwise
from metalport.runtime import session

PATH = Path(".cache/ports/mamba")


class RecurrentLM:
    """Caller owns state for a single unpadded prompt or equal-length batch."""
    def __init__(self, model):
        self.net = model
        self.a = [-layer.mixer.A_log.float().exp() for layer in model.backbone.layers]

    def __call__(self, ids, state=None):
        core = self.net.backbone
        h = core.embeddings(ids)
        updated = []
        if state is not None and len(state)!=len(core.layers):
            raise ValueError("One cache entry per layer required")
        for i,block in enumerate(core.layers):
            m = block.mixer
            history,initial = (None,None) if state is None else state[i]
            u,gate = m.in_proj(block.norm(h)).chunk(2,dim=-1)
            x,past = causal_depthwise(u,m.conv1d.weight,m.conv1d.bias,history)
            dt,b,c = torch.split(m.x_proj(x),[m.time_step_rank,m.ssm_state_size,m.ssm_state_size],-1)
            y,end = gated_scan(x,m.dt_proj(dt),self.a[i],b,c,m.D,gate,initial)
            h = h+m.out_proj(y)
            updated.append((past,end))
        return self.net.lm_head(core.norm_f(h[:,-1])),updated


def measure(fn,device,n=5):
    sync = torch.mps.synchronize if device=="mps" else lambda:None
    times = []
    for _ in range(n+1):
        sync()
        start = perf_counter()
        value = fn()
        sync()
        times.append((perf_counter()-start)*1000)
    return value,median(times[1:])


def error(actual, expected):
    e = float((actual.cpu()-expected).norm()/expected.norm().clamp_min(1e-10))
    if not e < .001 or not torch.equal(actual.cpu().argmax(-1),expected.argmax(-1)):
        raise ValueError(f"Logit validation failed: {e}")
    return e


def main(prompt, count, run_only):
    tokenizer = AutoTokenizer.from_pretrained(PATH,local_files_only=True)
    net = MambaForCausalLM.from_pretrained(PATH,local_files_only=True).eval()
    ids = tokenizer(prompt,return_tensors="pt").input_ids
    if not ids.numel():
        raise ValueError("Empty prompt")
    if run_only:
        lm = RecurrentLM(net.to("mps"))
        x,state,tokens = ids.to("mps"),None,[]
        for _ in range(count):
            logits,state = lm(x,state)
            x = logits.argmax(-1,keepdim=True)
            tokens.append(x)
            if int(x.item())==tokenizer.eos_token_id:
                break
        print(prompt+tokenizer.decode(torch.cat(tokens,1)[0].cpu(),skip_special_tokens=True))
        return
    cases = [ids,ids.repeat(1,128//ids.shape[1]+1)[:,:128].contiguous()]
    cpu = lambda x: net(x,use_cache=False).logits[:,-1]
    ref = [measure(lambda:cpu(x),"cpu",3) for x in cases]
    net.to("mps")
    lm = RecurrentLM(net)
    report = dict(prompt=prompt,prefill=[])
    for i,x in enumerate(cases):
        data = x.to("mps")
        (logits,state),ms = measure(lambda:lm(data),"mps")
        eager,mps = measure(lambda:cpu(data),"mps",3)
        split = max(1,x.shape[1]-1)
        if split<x.shape[1]:
            _,past = lm(data[:,:split])
            single,_ = lm(data[:,split:],past)
            err = error(single,ref[i][0])
        else:
            err = None
        row = dict(tokens=x.shape[1],cpu_ms=ref[i][1],mps_eager_ms=mps,metal_ms=ms,speedup=mps/ms,
                   relative_l2=error(logits,ref[i][0]),streaming_l2=err,baseline_l2=error(eager,ref[i][0]))
        report["prefill"].append(row)
        print(row,flush=True)
    data = ids.to("mps")
    logits,state = lm(data)
    def generate(cached):
        y = logits
        past = state
        tokens = []
        for i in range(count):
            next_id = y.argmax(-1,keepdim=True)
            tokens.append(next_id)
            if i+1<count:
                y,past = lm(next_id,past) if cached else lm(torch.cat([data,*tokens],1))
        return torch.cat(tokens,1)
    out,elapsed = measure(lambda:generate(True),"mps",3)
    check,base = measure(lambda:generate(False),"mps",3)
    if not torch.equal(out,check):
        raise ValueError("Cached continuation differs from recomputation")
    report.update(text=tokenizer.decode(out[0].cpu()),new_tokens=count,cached_ms=elapsed,
                  recompute_ms=base,decode_tokens_s=1000*(count-1)/elapsed,cache_speedup=base/elapsed)
    print(report["text"],elapsed,base)
    Path("evidence/mamba-lm.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prompt",default="The capital of France is")
    p.add_argument("--tokens",type=int,default=16)
    p.add_argument("--run",action="store_true",help="Generate directly without benchmarks")
    args = p.parse_args()
    if args.tokens<2:
        p.error("Need two or more tokens")
    torch.set_num_threads(4)
    with session("mps"):
        main(args.prompt,args.tokens,args.run)
