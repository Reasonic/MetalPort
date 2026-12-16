"""Unmodified Transformers SAM 2.1 image segmentation, placing only the caller."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
from statistics import median
from time import perf_counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=ROOT/'.cache/round41/sam'
OUT=ROOT/'outputs/round41'
LOCK=json.loads((HERE/'lock.json').read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def competitor(name):
    meta=json.loads((ROOT/'evidence/round15/competitors.json').read_bytes())
    folder=ROOT/'.cache/compare'/name
    arc=folder.with_suffix('.tgz')
    assert sha(arc)==meta['archive_sha256'][name]
    with tarfile.open(arc) as tar:
        for path in folder.rglob('*.py'):
            rel=str(path.relative_to(folder))
            assert path.read_bytes()==tar.extractfile(name+'-'+meta['competitors'][name]+'/'+rel).read()
    sys.path.insert(0,str(folder))
    assert Path(__import__(name).__file__).resolve().is_relative_to(folder)


def run(mode,impl):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    photo=ROOT/'.cache/round29/dog.jpg'
    assert sha(photo)==LOCK['dog']
    for name,digest in LOCK['files'].items():
        assert sha(BASE/name)==digest
    import torch
    from PIL import Image
    from transformers import Sam2Model,Sam2Processor
    import transformers
    assert transformers.__version__=='4.57.3'
    native_sync=torch.mps.synchronize
    host=torch.Tensor.cpu
    reference=torch.load(OUT/"reference.pt",weights_only=True,map_location="cpu") if mode!="cpu" else None
    memory=torch.mps.current_allocated_memory
    device='cpu' if mode=='cpu' else 'mps'
    sync=native_sync if device=='mps' else lambda:None
    report=dict(attention=impl,device=device,mode=mode,fallback='0',transformers=transformers.__version__,torch=torch.__version__)
    proc=Sam2Processor.from_pretrained(BASE,local_files_only=True)
    photo=Image.open(photo).convert('RGB')
    data=proc(images=photo,input_points=[[[[250,250]],[[195,155]]]],input_labels=[[[1],[1]]],return_tensors='pt')
    sizes=data.pop('original_sizes')
    report['inputs']={k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in data.items()}
    if mode in ('mpsify','TorchDevice'):
        competitor(mode)
    with ExitStack() as stack:
        active=None
        if mode in ('source','dynamic'):
            import metalport
            old='before' in sys.argv[1]
            assert Path(metalport.__file__).resolve().parent==(ROOT/'.cache/round41/before' if old else ROOT)/'metalport'
            options=dict(external_sdpa=True) if mode=='source' and impl=='sdpa' and not old else {}
            active=stack.enter_context(metalport.enable('mps',placement=mode,root=HERE,**options))
        else:
            stack.enter_context(torch.inference_mode())
        start=perf_counter()
        model,info=Sam2Model.from_pretrained(BASE,local_files_only=True,dtype=torch.float32,
            output_loading_info=True,attn_implementation=impl)
        assert not any(info.values()),info
        model.eval()
        if mode in ('native','cpu'):
            model=model.to(device)
            inputs={k:v.to(device) for k,v in data.items()}
        else:
            import backend
            model,inputs=backend.place(model,data)
        assert inputs['pixel_values'].shape==(1,3,1024,1024)
        assert all(t.device.type==device for t in inputs.values())
        assert all(p.device.type==device and p.dtype==torch.float32 for p in model.parameters())
        sync()
        report['setup_ms']=1000*(perf_counter()-start)
        assert report['inputs']=={k:hashlib.sha256(host(v).numpy().tobytes()).hexdigest() for k,v in inputs.items()}
        seen=[]
        def check(module,args,result):
            if isinstance(result,tuple):
                t=result[0]
            else:
                t=result.last_hidden_state
            assert t.device.type==device and t.dtype==torch.float32
            seen.append(list(t.shape))
        hooks=[m.register_forward_hook(check) for m in (model.vision_encoder,model.mask_decoder)]
        times=[]
        for i in range(4):
            sync()
            start=perf_counter()
            result=model(**inputs,multimask_output=True)
            sync()
            elapsed=1000*(perf_counter()-start)
            if not i:
                for h in hooks:
                    h.remove()
                report.update(first_ms=elapsed,shapes=seen)
                assert len(seen)==2
            else:
                times.append(elapsed)
            assert result.pred_masks.device.type==result.iou_scores.device.type==device
            assert result.pred_masks.dtype==torch.float32
            if i<3:
                del result
        report.update(ms=times,median_ms=median(times),live_bytes=memory() if device=='mps' else None)
        if active:
            report['calls']=dict(active.counts)
        logits=host(result.pred_masks)
        scores=host(result.iou_scores)
        masks=host(proc.post_process_masks(logits,host(sizes))[0])
        assert logits.is_cpu and scores.is_cpu and masks.is_cpu
        assert masks.shape==(2,3,500,500) and scores.shape==(1,2,3)
        assert logits.isfinite().all() and scores.isfinite().all() and masks.any()
        if mode=='cpu':
            if (OUT/'reference.pt').exists():
                for a,b in zip((logits,scores,masks),torch.load(OUT/'reference.pt',weights_only=True)):
                    torch.testing.assert_close(a,b)
            else:
                torch.save((logits,scores,masks),OUT/'reference.pt')
        else:
            rl,rs,rm=reference
            overlap=(masks & rm).sum((-2,-1)).double()/(masks | rm).sum((-2,-1)).clamp_min(1)
            report.update(mask_iou=overlap.tolist(),changed_pixels=int((masks!=rm).sum()),
                          score_error=(scores-rs).abs().max().item(),logit_error=(logits-rl).abs().max().item())
            print(overlap,masks.sum((-2,-1)),rm.sum((-2,-1)),report["score_error"],report["logit_error"])
            report['accepted']=bool(overlap.min()>.99 and report['score_error']<.001)
        report['model_scores']=scores.tolist()
        return report


if __name__=='__main__':
    key=sys.argv[1]
    dest=OUT/('fixed-'+key+'.json')
    assert not dest.exists()
    data=run(key.split('-')[0],'eager' if 'eager' in key else 'sdpa')
    print(key,data['median_ms'],data.get('changed_pixels'))
    dest.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
