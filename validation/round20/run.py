"""Isolated M5 trials. See README.md for the immutable upstream inputs."""
import ast
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import resource
import runpy
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / '.cache/round20'
OUT = ROOT / 'outputs/round20'
PINS = {
    'spy': ('sniklaus/pytorch-spynet', 'ef759f6a5be949e4f44ff7949d2abc6f5b6f03ed'),
    'depth': ('DepthAnything/Depth-Anything-V2', 'a561b849ebae10a6f5ef49e26c83cbbcd36c71bf'),
    'dino': ('facebookresearch/dinov2', '7764ea0f912e53c92e82eb78a2a1631e92725fc8'),
}
PROJECT = {k: CACHE / (repo.split('/')[1]+'-'+rev) for k,(repo,rev) in PINS.items()}
KERNELS = {'01-vector-add.py':'add_kernel', 'swiglu.py':'_fg_kernel', 'geglu.py':'_exact_forward_kernel'}
COMP = ['mpsify','TorchDevice']
IMAGES = PROJECT['spy'] / 'images'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def verify():
    files = [*CACHE.glob('checkpoints/*.pth'), CACHE/'torch/hub/checkpoints/spynet-sintel-final',
             IMAGES/'one.png', IMAGES/'two.png']
    for key, (repo, _) in PINS.items():
        arc = CACHE / (repo.split('/')[1]+'.tgz')
        files.append(arc)
        with tarfile.open(arc) as tar:
            for path in PROJECT[key].rglob('*.py'):
                assert path.read_bytes() == tar.extractfile(str(path.relative_to(CACHE))).read()
    competitors = json.loads((ROOT/'evidence/round15/competitors.json').read_bytes())
    for name in COMP:
        folder = ROOT/'.cache/compare'/name
        arc = folder.with_suffix('.tgz')
        assert sha(arc) == competitors['archive_sha256'][name]
        with tarfile.open(arc) as tar:
            for path in folder.rglob('*.py'):
                rel = str(path.relative_to(folder))
                assert path.read_bytes() == tar.extractfile(name+'-'+competitors['competitors'][name]+'/'+rel).read()
    for path, func in KERNELS.items():
        files.append(CACHE/path)
        lines = (CACHE/path).read_text().splitlines(keepends=True)
        body = ast.parse(''.join(lines)).body
        node = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == func)
        # Keep the original decorator and body. Exclude vendor drivers, wrappers and benchmarks.
        imports = [n for n in body if isinstance(n,ast.Import) and n.names[0].name.startswith('triton')]
        text = ''.join(lines[n.lineno-1] for n in imports)+''.join(lines[node.decorator_list[0].lineno-1:node.end_lineno])
        folder = CACHE/'kernels'
        folder.mkdir(exist_ok=True)
        (folder/(func+'.py')).write_text(text)
    lock = {str(f.relative_to(CACHE)):sha(f) for f in sorted(files)}
    target = HERE/'lock.json'
    assert json.loads(target.read_bytes()) == lock


def worker(key, mode, out):
    import numpy as np
    import torch
    if key=='dino':
        from PIL import Image
        raw = np.stack([np.asarray(Image.open(IMAGES/f).convert('RGB').resize((518,518))) for f in ('one.png','two.png')])
        x = (torch.from_numpy(raw).float()/255-torch.tensor([.485,.456,.406],device='cpu'))/torch.tensor([.229,.224,.225],device='cpu')
        x = x.permute(0,3,1,2).contiguous()
    sync = torch.mps.synchronize
    device = 'cpu' if mode=='cpu' else 'mps'
    if mode in COMP:
        lib = __import__(mode)
        assert Path(lib.__file__).resolve().is_relative_to(ROOT/'.cache/compare'/mode)
    port = mode in ('source','dynamic','cpu')
    if port:
        import metalport
        from metalport.compat import run_script
        assert Path(metalport.__file__).resolve().parents[1] == Path(os.environ['PORT_ROOT'])
    if key in KERNELS.values():
        import importlib
        with metalport.enable(device,root=CACHE/'kernels',placement='dynamic' if mode=='dynamic' else 'source') if port else nullcontext() as active:
            kernel = getattr(importlib.import_module(key),key)
            torch.manual_seed(108)
            trials = []
            for dtype in (torch.float32,torch.float16):
                for count in (1,1023,1024,1025,98432):
                    x,y = torch.randn(2,count,dtype=dtype)
                    if key=='add_kernel':
                        ref = x+y
                    elif key=='_fg_kernel':
                        ref = torch.nn.functional.silu(x.float()).to(dtype)*y
                    else:
                        ref = torch.nn.functional.gelu(x.float()).to(dtype)*y
                    x,y = x.to(device),y.to(device)
                    buf = torch.full((count+2,),float('nan'),device=device,dtype=dtype)
                    opts = {} if key=='add_kernel' else dict(LONG_INDEXING=0,enable_fp_fusion=True)
                    kernel[lambda meta: ((count+meta['BLOCK_SIZE']-1)//meta['BLOCK_SIZE'],)](
                        x,y,buf[1:-1],count,BLOCK_SIZE=1024,**opts)
                    if device=='mps':
                        sync()
                    assert buf.device.type==device and buf.dtype==dtype and buf[[0,-1]].isnan().all()
                    result = buf[1:-1].cpu()
                    tol = 0.004 if dtype==torch.float16 else 3e-6
                    torch.testing.assert_close(result,ref,atol=tol,rtol=tol)
                    trials.append([str(dtype),count,float((result-ref).abs().max())])
            calls = dict(active.counts) if active is not None else {}
            write(out/'result.json',dict(device=device,trials=trials,calls=calls))
        return
    root = PROJECT[key]
    placement = 'dynamic' if mode=='dynamic' else 'source'
    calls, layers, captured = {}, Counter(), []
    def check(t):
        assert t.device.type==device and t.dtype==torch.float32, (t.device,t.dtype)
    def observe(module, inputs, y):
        name = type(module).__name__
        if name in ('Conv2d','Linear','MemEffAttention','Network','DepthAnythingV2','DinoVisionTransformer'):
            check(inputs[0])
            check(y)
            if name in ('Conv2d','Linear'):
                check(module.weight)
            layers[name] += 1
            if name in ('Network','DepthAnythingV2','DinoVisionTransformer'):
                for x in inputs:
                    check(x)
                captured.append((module,inputs,y))
    # The depth CLI calls self.forward directly, bypassing nn.Module's hooks.
    def profile(frame,event,result):
        if event=='return' and frame.f_code.co_name=='forward' and result is not None:
            owner = frame.f_locals.get('self')
            if type(owner).__name__=='DepthAnythingV2':
                observe(owner,(frame.f_locals['x'],),result)
    if key=='depth' and mode!='cpu':
        sys.setprofile(profile)
    hook = torch.nn.modules.module.register_module_forward_hook(observe)
    if key=='dino' or (key=='depth' and mode=='cpu'):
        with metalport.enable(device, root=root, placement=placement) if port and key=='dino' else nullcontext() as active:
            if key=='dino':
                from dinov2.hub.backbones import dinov2_vits14
                net = dinov2_vits14(pretrained=False)
                net.load_state_dict(torch.load(CACHE/'checkpoints/dinov2_vits14_pretrain.pth',map_location='cpu',weights_only=True))
            else:
                from depth_anything_v2.dpt import DepthAnythingV2
                net = DepthAnythingV2(encoder='vits',features=64,out_channels=[48,96,192,384])
                net.load_state_dict(torch.load(CACHE/'checkpoints/depth_anything_v2_vits.pth',map_location='cpu',weights_only=True))
                x = torch.from_numpy(np.load(OUT/'control/depth/native/input.npy'))
            net.to(device).eval()(x.to(device))
            if active is not None:
                calls = dict(active.counts)
    else:
        entry = root/'run.py'
        args = (['--one',str(IMAGES/'one.png'),'--two',str(IMAGES/'two.png'),'--out',str(out/'out.flo')]
                if key=='spy' else ['--encoder','vits','--img-path',str(IMAGES/'one.png'),'--outdir',str(out),
                                     '--input-size','294','--pred-only','--grayscale'])
        if port:
            calls = run_script(entry,args,device,root=root,placement=placement)['calls']
        else:
            sys.argv = [str(entry),*args]
            runpy.run_path(str(entry),run_name='__main__')
    sys.setprofile(None)
    hook.remove()
    (model,inputs,y), = captured
    assert all(t.device.type==device for t in model.parameters())
    if key!='spy':
        assert layers['MemEffAttention']==12
    if key=='depth' and mode!='cpu':
        from PIL import Image
        assert Image.open(out/'one.png').size==(1024,416)
    if key=='spy':
        f = (out/'out.flo').read_bytes()
        assert f[:4]==b'PIEH' and list(np.frombuffer(f,dtype='<i4',offset=4,count=2))==[1024,416]
        np.testing.assert_array_equal(np.frombuffer(f,dtype='<f4',offset=12).reshape(416,1024,2),
                                      y[0].permute(1,2,0).cpu().numpy())
    if device=='mps':
        sync()
    assert torch.isfinite(y).all() and os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    np.save(out/'input.npy',inputs[0].cpu().numpy())
    np.save(out/'result.npy',y.cpu().numpy())
    ms = []
    if device=='mps':
        with metalport.enable(device,root=root,placement=placement) if port else nullcontext():
            for i in range(9):
                sync()
                start = time.perf_counter()
                result = model(*inputs)
                sync()
                if i>=2:
                    ms.append((time.perf_counter()-start)*1e3)
            torch.testing.assert_close(result,y,atol=1e-5,rtol=1e-5)
    write(out/'result.json',dict(device=device,torch=torch.__version__,shape=list(y.shape),layers=layers,
          calls=calls,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,ms=ms,
          input_sha256=sha(out/'input.npy'),output_sha256=sha(out/'result.npy')))


def launch(key, mode, tag):
    out = OUT/tag/key/mode
    out.mkdir(parents=True,exist_ok=True)
    if (out/'status.json').exists():
        return
    runtime = CACHE/'before' if tag in ('before','control') else ROOT
    paths = [PROJECT.get(key,CACHE/'kernels'),runtime]
    if mode in COMP:
        paths.insert(0,ROOT/'.cache/compare'/mode)
    env = dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,paths)),PORT_ROOT=str(runtime),
               PYTHONNOUSERSITE='1',PYTORCH_ENABLE_MPS_FALLBACK='0', TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',
               TORCH_HOME=str(CACHE/'torch'),HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',MPLCONFIGDIR=str(CACHE/'mpl'))
    env['METALPORT_OPTIONAL_XFORMERS'] = '1' if tag in ('r1','r2','r3','width') else '0'
    start = time.perf_counter()
    proc = subprocess.run([sys.executable,'-B','-P',__file__,'worker',key,mode,out],cwd=CACHE,env=env,
                          capture_output=True,text=True,timeout=180)
    (out/'stderr.log').write_text(proc.stderr)
    (out/'stdout.log').write_text(proc.stdout)
    data = dict(exit=proc.returncode,wall_s=time.perf_counter()-start)
    if proc.returncode==0:
        data.update(json.loads((out/'result.json').read_bytes()))
    else:
        data['error']=(proc.stderr.splitlines() or ['empty stderr'])[-1][:180]
    write(out/'status.json',data)
    print(tag,key,mode,data.get('error',data.get('calls')),flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['worker']:
        import torch
        with torch.inference_mode():
            worker(*sys.argv[2:4],Path(sys.argv[4]))
    else:
        verify()
        for spec in sys.argv[1:]:
            tag,keys,modes = spec.split(':')
            for k in keys.split(','):
                for m in modes.split(','):
                    launch(k,m,tag)
