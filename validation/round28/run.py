"""Pinned unchanged Mamba-2 CLI, independent forwards and state comparisons."""
from pathlib import Path
import json
import hashlib
import tarfile
import sys
import os
import subprocess
from time import perf_counter
import resource

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round28'
B=ROOT/'.cache/round28'
SRC=B/'mamba'
BENCH=SRC/'benchmarks/benchmark_generation_mamba_simple.py'
REV='95d8aba8a8c75aedcaa6143713b11e745e7cd0d9'
WEIGHT_REV='3a5aea0c25d0fb43cc360e2c2aac82c26e3eed49'
MODEL='state-spaces/mamba2-130m'
PROMPT='The capital of France is'
LOCK={'mamba.tgz':'5268552f5056debcc01d0ad55c3980cc8ecf4bc1792863f75ef3b1c32108c6e8',
      'pytorch_model.bin':'f786aff903d8b6f2cef67ff2b1db06a9f44e7780340e6ea6d3dead16b52fc501',
      'config.json':'b4ff95783684446fdaa9633244f7d2f8f9b3809a29f70f24ddb0803f344bc561'}


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify():
    for k,v in LOCK.items():
        assert sha(B/k)==v
    with tarfile.open(B/'mamba.tgz') as t:
        for m in t:
            if not m.isfile() or not m.name.endswith('.py'):
                continue
            rel=Path(*Path(m.name).parts[1:])
            if rel.parts[0]!='mamba_ssm' and rel!=BENCH.relative_to(SRC):
                continue
            p=SRC/rel
            assert p.resolve().is_relative_to(SRC.resolve())
            p.parent.mkdir(parents=True,exist_ok=True)
            payload=t.extractfile(m).read()
            if not p.exists():
                p.write_bytes(payload)
            assert p.read_bytes()==payload
    (B/MODEL).mkdir(parents=True,exist_ok=True)
    for name in ('config.json','pytorch_model.bin'):
        path=B/MODEL/name
        if not path.exists():
            path.symlink_to(B/name)
        assert path.resolve()==B/name
    if not (B/'EleutherAI').exists():
        (B/'EleutherAI').symlink_to(ROOT/'.cache/round18/EleutherAI',target_is_directory=True)


def worker(mode,job,dest):
    import torch
    if mode in ('mpsify','TorchDevice'):
        assert Path(sys.modules[mode].__file__).resolve().is_relative_to(ROOT/'.cache/compare'/mode)
    else:
        import metalport
        assert Path(metalport.__file__).resolve().parent==Path(os.environ['RUNTIME'])/'metalport'
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    device='cpu' if mode=='cpu' else 'mps'
    sync=torch.mps.synchronize if device=='mps' else lambda:None
    assert not torch.serialization.get_unsafe_globals_in_checkpoint(B/'pytorch_model.bin')
    sync()
    placement='dynamic' if mode=='dynamic' else 'source'
    if job=='cli':
        args=['--model-name',MODEL,'--prompt',PROMPT,'--topk','1','--genlen','8']
        if mode in ('mpsify','TorchDevice'):
            import runpy
            sys.argv=[str(BENCH),*args]
            runpy.run_path(str(BENCH),run_name='__main__')
            raise AssertionError('Review placement before accepting competitor output')
        logits=[]
        def hook(m,x,y):
            if type(m).__name__=='MambaLMHeadModel':
                assert x[0].device.type==y.logits.device.type==device and y.logits.dtype==torch.float16
                logits.append(y.logits[0,-1].detach().clone())
        handle=torch.nn.modules.module.register_module_forward_hook(hook)
        info=metalport.compat.run_script(BENCH,args,device,root=SRC,placement=placement)
        handle.remove()
        assert len(logits)==32
        outputs=torch.stack(logits).view(4,8,-1)
        assert outputs.isfinite().all() and torch.equal(outputs,outputs[:1].expand_as(outputs))
        torch.save(outputs[0].cpu(),dest/'cli.pt')
        return dict(calls=info['calls'],ids=outputs[0].argmax(-1).tolist(),dtype=str(outputs.dtype))
    with metalport.enable(device,root=SRC,placement=placement) as active:
        from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
        from mamba_ssm.models.config_mamba import MambaConfig
        from mamba_ssm.utils.generation import InferenceParams
        from transformers import AutoTokenizer
        cfg=MambaConfig(**json.loads((B/'config.json').read_bytes()))
        model=MambaLMHeadModel(cfg).eval()
        model.load_state_dict(torch.load(B/'pytorch_model.bin',map_location='cpu',weights_only=True),strict=True)
        model.to(device)
        assert all(p.device.type==device and p.dtype==torch.float32 for p in model.parameters())
        tok=AutoTokenizer.from_pretrained('EleutherAI/gpt-neox-20b',local_files_only=True)
        rows=[]
        for i,prompt in enumerate([PROMPT,'The answer to the question about a red boat sailing past a lighthouse is']):
            tokens=tok(prompt,return_tensors='pt').input_ids.to(device)
            full=model(tokens).logits
            assert full.device.type==device and full.isfinite().all()
            cache=InferenceParams(64,1)
            cut=tokens.size(1)-3
            a=model(tokens[:,:cut],inference_params=cache).logits
            pieces=[a]
            for t in range(cut,tokens.size(1)):
                cache.seqlen_offset=t
                pieces.append(model(tokens[:,t:t+1],inference_params=cache).logits)
            cached=torch.cat(pieces,1)
            whole=InferenceParams(64,1)
            prefill=model(tokens,inference_params=whole).logits
            def state(c):
                return torch.cat([t.flatten() for k in range(24) for t in c.key_value_memory_dict[k]])
            final=state(cache)
            ref=state(whole)
            assert final.device.type==device and final.isfinite().all() and ref.isfinite().all()
            def error(x,y):
                return dict(max_abs=float((x-y).abs().max()),relative_l2=float((x-y).norm()/y.norm()))
            row=dict(tokens=tokens.numel(),cached=error(cached,full),prefill=error(prefill,full),state=error(final,ref))
            assert all(row[k]['relative_l2']<.001 for k in ('cached','prefill','state')),row
            times=[[],[]]
            if device=='mps':
                for r in range(5):
                    for j in (r%2,1-r%2):
                        c=InferenceParams(64,1) if j else None
                        sync()
                        start=perf_counter()
                        y=model(tokens,inference_params=c).logits
                        sync()
                        elapsed=(perf_counter()-start)*1e3
                        if r:
                            times[j].append(elapsed)
                        torch.testing.assert_close(y, prefill if j else full)
            row['ms']=times
            rows.append(row)
            torch.save(dict(logits=full.cpu(),state=ref.cpu()),dest/f'out{i}.pt')
        return dict(calls=dict(active.counts),rows=rows)


def launch(tag,mode,job):
    dest=OUT/tag/mode/job
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'status.json').exists():
        return
    runtime=(ROOT/'.cache/round28/before' if mode=='before' else
             ROOT/'.cache/compare'/mode if mode in ('mpsify','TorchDevice') else ROOT)
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,[runtime,SRC])),HF_HUB_OFFLINE='1',RUNTIME=str(runtime),
             OMP_NUM_THREADS='4',TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',PYTORCH_ENABLE_MPS_FALLBACK='0')
    start=perf_counter()
    proc=subprocess.run([sys.executable,'-B','-P',__file__,'worker',mode,job,dest],env=env,cwd=B,capture_output=True,text=True,timeout=180)
    row=dict(exit=proc.returncode,wall_s=perf_counter()-start)
    for key in ('stdout','stderr'):
        (dest/f'{key}.log').write_text(getattr(proc,key))
    if proc.returncode:
        row['error']=proc.stderr.strip().splitlines()[-1][:150]
    else:
        row.update(json.loads((dest/'run.json').read_bytes()))
    (dest/'status.json').write_text(json.dumps(row,indent=2)+'\n')
    print(tag,mode,job,row.get('error',row.get('ids',row.get('rows'))),flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['worker']:
        mode,job=sys.argv[2:4]
        if mode in ('mpsify','TorchDevice'):
            __import__(mode)
        else:
            import metalport.compat
        r=worker(mode,job,Path(sys.argv[4]))
        r.update(mode=mode,device='cpu' if mode=='cpu' else 'mps',fallback='0',
                 peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        (Path(sys.argv[4])/'run.json').write_text(json.dumps(r,indent=2)+'\n')
    else:
        verify()
        for spec in sys.argv[1:]:
            launch(*spec.split(':'))
        verify()
