"""Resident benchmark. Competitors and direct PyTorch receive explicit operator bindings."""
from contextlib import nullcontext
import argparse, hashlib, importlib, statistics, types
from run import (Path, B, E, HERE, OUT, ROOT, competitors, models, pairs, env, src,
                 sha, read, write, prepare, collections, os, resource, subprocess, sys, time)

base=OUT/'resident'
def worker(k,mode,path,*,meter=None):
    start=time.perf_counter()
    import numpy as np, torch
    from PIL import Image
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    torch.manual_seed(108)
    sync=torch.mps.synchronize
    sync()
    import metalport
    from metalport import scan, motion, splat
    from metalport.placement import place
    from metalport.runtime import session, Adapter
    auto=mode in ('dynamic','source','calibrated')
    placement='source' if mode=='calibrated' else mode
    case=src(k)
    # Keep the exact same kernel functions across runtimes. This deliberately
    # supplies missing extensions, only for this separate timing control.
    if not auto:
        if k in models:
            sys.modules['mamba_ssm.ops.selective_scan_interface']=scan
        else:
            sys.modules['softsplat']=splat
            mod=types.ModuleType('correlation')
            mod.FunctionCorrelation=motion.correlate4
            sys.modules['correlation']=mod
    ctx=metalport.enable('mps',root=case,placement=placement,tune_metal=mode=='calibrated') if auto else nullcontext()
    sys.argv=[str(case/'run.py')]
    with ctx as active:
        if k in models:
            from timm.models import create_model,load_checkpoint
            from timm.data import create_transform,resolve_data_config
            importlib.import_module('models.mamba_vision')
            net=create_model({'tiny':'mamba_vision_T','tiny2':'mamba_vision_T2'}[k])
            checkpoint=B/(k+'.pth.tar')
            assert sha(checkpoint)==read(HERE/'lock.json')['sha256'][checkpoint.name]
            with torch.serialization.safe_globals([argparse.Namespace]):
                load_checkpoint(net,str(checkpoint),False)
            cfg=resolve_data_config({},model=net,use_test_size=True)
            image=Image.open(B/'data/inputs/Grove2.png').convert('RGB')
            inp=[create_transform(**cfg,is_training=False)(image)[None]]
            def forward():return net(*x)
        else:
            # The harness's own module is named run too.
            sys.modules.pop('run',None)
            sys.path.insert(0,str(case))
            video=importlib.import_module('run')
            assert Path(video.__file__).resolve()==case/'run.py'
            if auto:
                net=video.Network()
            else:
                # The upstream checkpoint contains CUDA storage tags.
                # Match CPU checkpoint loading before placement in the
                # controls only. Restore Torch Hub before any forward.
                from functools import partial
                from unittest.mock import patch
                loader=partial(torch.hub.load_state_dict_from_url,map_location='cpu')
                with patch.object(torch.hub,'load_state_dict_from_url',loader):
                    net=video.Network()
            def tensor(i):
                pixels=np.asarray(Image.open(case/f'middlebury/RubberWhale/frame{i}.png'))
                a=np.ascontiguousarray(pixels[:,:,::-1].transpose(2,0,1).astype('float32')*(1.0/255.))
                return torch.from_numpy(a)[None]
            inp=[tensor(10),tensor(11)]
            def forward():return net(*x,[.5])[0]
        input_hash=hashlib.sha256(b''.join(t.numpy().tobytes() for t in inp)).hexdigest()
        net.eval()
        if mode in competitors:
            lib=__import__(mode)
            assert Path(lib.__file__).resolve().is_relative_to(ROOT/'.cache/compare'/mode)
        def move(t):
            if mode in ('native','scatter'):return t.to('mps')
            if placement=='source':return place(t.cuda)
            return t.cuda()
        net=move(net)
        x=[move(t) for t in inp]
        sync()
        setup=time.perf_counter()-start
        def check(t):assert t.device.type=='mps' and t.dtype==torch.float32
        for t in [*x,*net.parameters()]:check(t)
        layers=collections.Counter()
        def hook(m,arg,y):
            name=type(m).__name__
            if name in ('Conv2d','Linear','MambaVisionMixer'):
                check(arg[0]);check(y)
                layers[name]+=1
        h=torch.nn.modules.module.register_module_forward_hook(hook)
        # Build the upstream backwarp grid once. Its .cuda() call is absent
        # from subsequent forwards. No placement shim remains in native trials.
        if k=='cuda' and mode in ('native','scatter'):
            with metalport.enable('mps'):forward()
            sync()
            layers.clear()
        overrides={'splat':Adapter('scatter',splat._scatter)} if mode=='scatter' else {}
        timing=session('mps',overrides) if not auto else nullcontext(active.counts)
        with timing as counts:
            first=time.perf_counter()
            y=forward()
            sync()
            first_ms=(time.perf_counter()-first)*1000
            h.remove()
            check(y)
            assert layers['Conv2d'] and torch.isfinite(y).all()
            for _ in range(2):y=forward()
            sync()
            times=[]
            for _ in range(5):
                t=time.perf_counter()
                y=forward()
                sync()
                times.append((time.perf_counter()-t)*1000)
            extra={}
            if meter is not None:
                y,extra['energy']=meter(forward,sync)
            check(y)
            assert os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')=='0'
            a=y.cpu().numpy()
            assert np.isfinite(a).all()
            np.save(path.with_suffix('.npy'),a,allow_pickle=False)
            if mode=='calibrated':extra['calibration']=active.choices.reports
            write(path,dict(**extra,first_ms=first_ms,ms=times,median_ms=statistics.median(times),setup_s=setup,
                rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,device='mps',
                dtype='float32',fallback='0',layers=layers,calls=counts,input_sha256=input_hash,
                output_sha256=sha(path.with_suffix('.npy'))))
def launch(k,m,i):
    folder=OUT/'calibration' if i>=3 else base
    folder.mkdir(parents=True,exist_ok=True)
    p=folder/f'{k}-{i}-{m}.json'
    if p.exists():return
    where=env(k,m,'resident')
    # Import the harness, then put upstream first in the child for loading.
    where['PYTHONPATH']=str(HERE)+os.pathsep+where['PYTHONPATH']
    start=time.perf_counter()
    r=subprocess.run([sys.executable,'-B','-P',__file__,'worker',k,m,p],cwd=src(k),
        env=where,text=True,capture_output=True,timeout=120)
    p.with_suffix('.log').write_text(r.stdout+'\n'+r.stderr)
    if r.returncode:
        print(k,i,m,'failed',r.stderr.splitlines()[-1][:110],flush=True)
    else:
        row=read(p)
        row['process_s']=time.perf_counter()-start
        write(p,row)
        print(k,i,m,round(row['median_ms'],3),flush=True)
def order():
    for i in range(3):
        for j,k in enumerate(['tiny','cuda','tiny2']):
            modes=['native','source','dynamic',*competitors]
            if k=='cuda':modes.append('scatter')
            n=(2*i+j)%len(modes)
            for m in modes[n:]+modes[:n]:yield k,m,i
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(sys.argv[2],sys.argv[3],Path(sys.argv[4]))
    else:
        base.mkdir(parents=True,exist_ok=True)
        prepare()
        if sys.argv[1]=='calibrate':
            for i in (3,4,5):
                for m in (['source','calibrated'] if i%2 else ['calibrated','source']):launch('cuda',m,i)
        else:
            for k,m,i in order():
                if i<int(sys.argv[1]):launch(k,m,i)
