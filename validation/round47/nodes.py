"""Invoke upstream ComfyUI VFI nodes directly. One backend per fresh process."""
import collections
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
import tarfile
from time import perf_counter
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.cache/round47'
OUT=ROOT/'outputs/round47'
VFI=BASE/'frame'
LOCK=json.loads((Path(__file__).parent/'lock.json').read_bytes())


def verify():
    for file,info in LOCK.items():
        p=BASE/file
        assert hashlib.sha256(p.read_bytes()).hexdigest()==info['sha256']
        if file.endswith('.tar.gz'):
            folder=BASE/file.split('.')[0]
            with tarfile.open(p) as archive:
                files={m.name.split('/',1)[1]:hashlib.sha256(archive.extractfile(m).read()).digest()
                       for m in archive if m.isfile() and m.name.endswith(('.py','config.yaml','real0.png','real1.png'))}
                for path in [*folder.rglob('*.py'), *([folder/'config.yaml',*folder.glob('demo_frames/real?.png')] if folder==VFI else [])]:
                    assert hashlib.sha256(path.read_bytes()).digest()==files[path.relative_to(folder).as_posix()]


def run(mode):
    intermediate=mode.startswith('grid-')
    mode=mode.removeprefix('grid-')
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    verify()
    sys.path[:0]=[str(VFI),str(BASE/'comfy')]
    from comfy.cli_args import args
    args.cpu=mode=='cpu'
    from comfy.model_management import get_torch_device
    device='cpu' if args.cpu else 'mps'
    assert get_torch_device().type==device
    frames=torch.from_numpy(np.stack([np.array(Image.open(VFI/f'demo_frames/real{i}.png').convert('RGB').resize(
        (256,144),Image.Resampling.LANCZOS)) for i in range(2)])).float()/255
    sync=(lambda:None) if args.cpu else torch.mps.synchronize
    report=dict(mode=mode,device=device,fallback='0',torch=torch.__version__,nodes={})
    with ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        # The AMT file uses a legacy spelling for OrderedDict. No arbitrary pickle loading.
        assert torch.serialization.get_unsafe_globals_in_checkpoint(VFI/'ckpts/amt/amt-s.pth')==['typing.OrderedDict']
        stack.enter_context(torch.serialization.safe_globals([(collections.OrderedDict,'typing.OrderedDict')]))
        active=None
        if mode in ('source','dynamic','before'):
            import metalport
            runtime=BASE/'grid' if intermediate else BASE/'before' if mode=='before' else ROOT
            assert Path(metalport.__file__).resolve().parent==runtime/'metalport'
            active=stack.enter_context(metalport.enable(device,root=VFI,placement='source' if mode=='before' else mode))
        elif mode in ('mpsify','TorchDevice'):
            sys.path.insert(0,str(ROOT/'validation/round41'))
            from segment import competitor
            competitor(mode)
        elif mode in ('cpu','mapped'):
            # Explicit checkpoint remapping only in assisted references.
            load=torch.load
            def mapped(path):
                return load(path,map_location='cpu',weights_only=True)
            stack.enter_context(patch.object(torch,'load',mapped))
            if mode=='mapped':
                # Explicit assisted MPS implementation for PyTorch 2.9.1.
                original=torch.nn.functional.grid_sample
                def assisted(input,grid,mode='bilinear',padding_mode='zeros',align_corners=None):
                    if padding_mode=='border':
                        assert align_corners is True and mode=='bilinear'
                        grid=grid.clamp(-1,1)
                        padding_mode='zeros'
                    return original(input.contiguous(),grid.contiguous(),mode,padding_mode,align_corners)
                stack.enter_context(patch.object(torch.nn.functional,'grid_sample',assisted))
        else:
            assert mode=='native'
        from vfi_models.ifrnet import IFRNet_VFI
        from vfi_models.amt import AMT_VFI
        for name,node,file,network in [('ifrnet',IFRNet_VFI,'IFRNet_S_Vimeo90K.pth','IRFNet_S'),
                                       ('amt',AMT_VFI,'amt-s.pth','AMT_S')]:
            def invoke():
                return node().vfi(file,frames.clone(),clear_cache_after_n_frames=10,multiplier=2)[0]
            captured=[]
            def capture(model,inputs,kwargs,output):
                if type(model).__name__==network:
                    captured.append((model,inputs,kwargs))
            hook=torch.nn.modules.module.register_module_forward_hook(capture,with_kwargs=True)
            try:
                sync()
                t=perf_counter()
                out=invoke()
                sync()
                first=(perf_counter()-t)*1000
            except (RuntimeError,ValueError,TypeError) as exc:
                if mode not in ('native','mpsify','TorchDevice'):
                    raise
                if 'Unsupported Border padding mode' in str(exc):
                    reason='MPS border padding unsupported'
                elif name=='amt' and 'deserialize' in str(exc) and 'CUDA' in str(exc):
                    reason='CUDA checkpoint device unavailable'
                elif name=='amt' and mode=='mpsify' and 'isinstance() arg 2' in str(exc):
                    reason='CUDA device type check failed during checkpoint load'
                elif name=='amt' and mode=='TorchDevice' and 'Expected a cuda device' in str(exc):
                    reason='CUDA checkpoint rejected MPS device'
                else:
                    raise
                report['nodes'][name]=dict(error=reason)
                continue
            finally:
                hook.remove()
            assert len(captured)==1
            model,inputs,kwargs=captured[0]
            assert all(v.device.type==device for v in [*model.parameters(),*inputs] if isinstance(v,torch.Tensor))
            assert out.shape==(3,*frames.shape[1:]) and out.device.type=='cpu' and out.isfinite().all()
            assert torch.equal(out[::2],frames)
            pred=out[1].clone()
            if mode=='cpu':
                np.save(OUT/(name+'-cpu.npy'),pred.numpy())
            if mode=='mapped':
                np.save(OUT/(name+'-mapped.npy'),pred.numpy())
            ref=torch.from_numpy(np.load(OUT/(name+'-cpu.npy')))
            diff=(pred-ref).double()
            rmse=float(diff.square().mean().sqrt())
            mapped_ref=ref if mode=='cpu' else torch.from_numpy(np.load(OUT/(name+'-mapped.npy')))
            delta=float((pred-mapped_ref).abs().max())
            if mode=='before' and name=='amt':
                report['nodes'][name]=dict(max_abs_cpu=float(diff.abs().max()),rmse_cpu=rmse,max_abs_mapped=delta)
                continue
            assert rmse<1e-4 and delta<1e-3,(name,rmse,delta)
            times=[]
            for i in range(6):
                sync()
                t=perf_counter()
                y=model(*inputs,**kwargs)
                sync()
                elapsed=(perf_counter()-t)*1000
                if i:
                    times.append(elapsed)
                if name=='amt':
                    y=y['imgt_pred']
                assert y.device.type==device and y.dtype==torch.float32
                torch.testing.assert_close(y[0].permute(1,2,0).cpu(),pred,atol=2e-5,rtol=2e-5)
            full=[]
            for _ in range(3):
                sync()
                t=perf_counter()
                check=invoke()
                sync()
                full.append((perf_counter()-t)*1000)
                torch.testing.assert_close(check,out,atol=2e-5,rtol=2e-5)
            item=dict(shape=list(out.shape),first_node_ms=first,full_ms=full,median_node_ms=median(full),
                      resident_ms=times,median_resident_ms=median(times),max_abs_cpu=float(diff.abs().max()),
                      rmse_cpu=rmse,psnr_cpu=min(160.,float(-20*np.log10(max(1.e-8,rmse)))),
                      max_abs_mapped=delta if mode!='cpu' else None,network=network,device=device)
            report['nodes'][name]=item
            print(mode,name,item['median_node_ms'],item['median_resident_ms'],rmse,delta,flush=True)
        if active:
            report['calls']=dict(active.counts)
    return report


if __name__=='__main__':
    mode=sys.argv[1]
    result=run(mode)
    name=mode if mode.startswith('grid-') else 'nodes-'+mode
    (OUT/(name+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
