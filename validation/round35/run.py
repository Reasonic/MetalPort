"""Official Qwen checkpoints and independently packed Marlin projections."""
import os
import json
import sys
from statistics import median
from time import perf_counter
import hashlib
from safetensors.torch import load_file,save_file
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM,AutoTokenizer
import metalport
from metalport.packed import unpack_state_dict
from pathlib import Path
from control import ROOT,OUT,LOCK,B,marlin,control,verify

BASE=ROOT/'.cache/ports/qwen'
PROMPTS=['A red sailboat passes a lighthouse in the rain.',
         'Explain why a compass needle points north in a single sentence.']


def build_marlin():
    cls=marlin()
    prior=json.loads((ROOT/'evidence/round22/results.json').read_bytes())['attention']['flash-qwen-source']['sha256']
    with (BASE/'model.safetensors').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==prior['model.safetensors']
    model=load_file(BASE/'model.safetensors')
    for size in (-1,128):
        state={}
        for index in (0,11,23):
            name=f'model.layers.{index}.mlp.gate_proj'
            weight=model[name+'.weight'].half()
            n,k=weight.shape
            layer=cls(k,n,size)
            group=k if size==-1 else size
            scales=(weight.reshape(n,-1,group).float().abs().amax(2)/7.).half()
            linear=torch.nn.Linear(k,n,bias=False,device='meta')
            linear.weight=torch.nn.Parameter(weight,requires_grad=False)
            layer.pack(linear,scales)
            state[name+'.B']=layer.B
            state[name+'.s']=layer.s
            full=scales.repeat_interleave(group,1)
            state[name+'.reference']=((weight/full).round().clamp(-8,7).float()*full.float()).contiguous()
        save_file(state,B/f'marlin{size}.safetensors')


def run(mode,fmt):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    device='cpu' if mode=='cpu' else 'mps'
    sync=torch.mps.synchronize if device=='mps' else lambda:None
    report=dict(device=device,mode=mode,format=fmt,fallback='0')
    with metalport.enable(device,root=Path(__file__).parent,
                          placement='dynamic' if mode=='dynamic' else 'source') as active:
        if fmt=='marlin':
            report['cases']=[]
            for size in (-1,128):
                path=B/f'marlin{size}.safetensors'
                state=load_file(path)
                t=perf_counter()
                bank=unpack_state_dict(state,layout='marlin',group_size=size,device=device)
                sync()
                ms=(perf_counter()-t)*1e3
                errors=[]
                for key,w in bank.items():
                    if key.endswith('.weight'):
                        ref=bank[key[:-7]+'.reference']
                        assert w.is_mps and torch.equal(w.cpu(),ref)
                        x=torch.randn(5,w.size(1),generator=torch.Generator().manual_seed(121))
                        y=x.to(device)@w.T
                        target=x@ref.T
                        torch.testing.assert_close(y.cpu(),target,atol=2e-5,rtol=1e-4)
                        errors.append(float((target-y.cpu()).abs().max()))
                assert len(errors)==3
                report['cases'].append(dict(group=size,exact=True,ms=ms,errors=errors,
                                             sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        else:
            config='config-'+('AWQ' if fmt=='awq' else 'GPTQ-Int4')+'.json'
            for f in (config,fmt+'.safetensors',fmt+'.py'):
                verify(f)
            cfg=json.loads((B/config).read_bytes())
            quant=cfg.pop('quantization_config')
            assert quant['quant_method']==fmt and quant['bits']==4 and quant['group_size']==128
            if fmt=='awq':
                assert quant['version']=='gemm'
            state=load_file(B/(fmt+'.safetensors'))
            names=[k[:-8] for k in state if k.endswith('.qweight')]
            assert len(names)==168
            if 'lm_head.weight' in state:
                if not torch.equal(state['lm_head.weight'],state['model.embed_tokens.weight']):
                    cfg['tie_word_embeddings']=False
            elif cfg['tie_word_embeddings']:
                state['lm_head.weight']=state['model.embed_tokens.weight']
            else:
                raise ValueError('Missing output head')
            net=Qwen2ForCausalLM(Qwen2Config(**cfg)).eval().to(device)
            t=perf_counter()
            if mode=='cpu':
                bank={k:v for k,v in state.items() if not k.endswith(('.qweight','.qzeros','.scales','.g_idx'))}
                for name in names:
                    bank[name+'.weight']=control(state,name,fmt)
            else:
                bank=unpack_state_dict(state,layout='awq-gemm' if fmt=='awq' else 'gptq-v1',group_size=128,device=device)
            sync()
            report['unpack_s']=perf_counter()-t
            if device=='mps':
                for name in names:
                    actual=bank[name+'.weight']
                    assert actual.is_mps and torch.equal(actual.cpu(),control(state,name,fmt)),name
                report['exact_matrices']=len(names)
            net.load_state_dict(bank,strict=True)
            assert all(p.device.type==device and p.dtype==torch.float32 for p in net.parameters())
            tokenizer=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
            rows=[]
            logits=[]
            for prompt in PROMPTS:
                x=tokenizer(prompt,return_tensors='pt').input_ids.to(device)
                def call(inp):
                    return net(inp,use_cache=False).logits[0,-1]
                y=call(x)
                ms=[]
                for _ in range(5):
                    sync()
                    t=perf_counter()
                    z=call(x)
                    sync()
                    ms.append((perf_counter()-t)*1e3)
                    torch.testing.assert_close(y,z)
                results=[]
                for _ in range(8):
                    y=call(x)
                    assert y.device.type==device
                    results.append(y)
                    x=torch.cat([x,y.argmax().reshape(1,1)],1)
                y=torch.stack(results).cpu()
                assert y.isfinite().all()
                logits.append(y)
                rows.append(dict(ms=ms,median_ms=median(ms),tokens=y.argmax(-1).tolist()))
            report.update(rows=rows,tied=cfg['tie_word_embeddings'])
            torch.save(torch.stack(logits),OUT/f'{mode}-{fmt}.pt')
        report['calls']=dict(active.counts)
        (OUT/f'{mode}-{fmt}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(mode,fmt,report['calls'],report.get('rows',report.get('cases')),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='pack':
        build_marlin()
    else:
        run(*sys.argv[1:3])
