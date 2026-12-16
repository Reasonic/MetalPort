"""Reproducible isolated jobs. See README.md for the local cache layout."""
import ast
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
from contextlib import nullcontext

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT/'.cache/round21'
OUT = ROOT/'outputs/round21'
STYLE = CACHE/'stylegan2-pytorch-bef283a1c24087da704d16c30abc8e36e63efa0e'
DEEP = CACHE/'DeepSeek-V3-9b4e9788e4a3a731f7567338ed15d3ec549ce03b'
COMP = ['TorchDevice','mpsify']
SOURCES = {'style': STYLE, 'fixed': STYLE, 'quant': DEEP/'inference',
           'softmax': CACHE/'ops', 'gemm': CACHE/'ops'}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def prepare():
    for f,h in json.loads((HERE/'lock.json').read_bytes()).items():
        assert sha(CACHE/f)==h,f
    for folder in [STYLE,DEEP]:
        with tarfile.open(CACHE/(folder.name.rsplit('-',1)[0]+'.tgz')) as archive:
            for path in folder.rglob('*'):
                if path.suffix in ('.py','.cpp','.cu','.h'):
                    assert archive.extractfile(str(path.relative_to(CACHE))).read()==path.read_bytes()
    pins = json.loads((ROOT/'evidence/round15/competitors.json').read_bytes())
    for name in COMP:
        folder = ROOT/'.cache/compare'/name
        arc = folder.with_suffix('.tgz')
        assert sha(arc)==pins['archive_sha256'][name]
        with tarfile.open(arc) as archive:
            for f in folder.rglob('*.py'):
                assert archive.extractfile(name+'-'+pins['competitors'][name]+'/'+str(f.relative_to(folder))).read()==f.read_bytes()
    (CACHE/'ops').mkdir(exist_ok=True)
    for filename,func in [('02-fused-softmax.py','softmax_kernel'),('03-matrix-multiplication.py','matmul_kernel')]:
        source = (CACHE/filename).read_text()
        lines = source.splitlines(keepends=True)
        body = ast.parse(source).body
        node = next(n for n in body if isinstance(n,ast.FunctionDef) and n.name==func)
        # Isolate the complete JIT definition, omitting vendor autotuning and host driver code.
        assert ast.unparse(node.decorator_list[-1])=='triton.jit'
        text = ''.join(lines[n.lineno-1] for n in body if isinstance(n,ast.Import) and n.names[0].name.startswith('triton'))
        text += ''.join(lines[node.decorator_list[-1].lineno-1:node.end_lineno])
        (CACHE/'ops'/(func+'.py')).write_text(text)


def worker(key,mode,d):
    import torch
    import numpy as np
    sync = torch.mps.synchronize
    torch.manual_seed(108)
    device = 'cpu' if mode=='cpu' else 'mps'
    placement = 'dynamic' if mode=='dynamic' else 'source'
    src = SOURCES[key]
    if mode in COMP:
        assert Path(__import__(mode).__file__).resolve().is_relative_to(ROOT/'.cache/compare'/mode)
    else:
        import metalport
        from metalport.compat import run_script
        assert Path(metalport.__file__).resolve().parents[1]==Path(os.environ['PORT'])
    def context():
        return nullcontext() if mode in COMP else metalport.enable(device,root=src,placement=placement)
    data = dict(device=device,torch=torch.__version__,fallback=os.environ['PYTORCH_ENABLE_MPS_FALLBACK'])
    if key=='style':
        entry = STYLE/'generate.py'
        args = ['--pics','1','--size','1024','--ckpt',str(CACHE/'ffhq.pt')]
        (d/'sample').mkdir(exist_ok=True)
        hooks = {}
        def check(mod,x,y):
            name = type(mod).__name__
            if name in ('Generator','ModulatedConv2d','FusedLeakyReLU','Blur','Upsample'):
                if name=='Generator':
                    assert x[0][0].device.type==device and all(p.device.type==device for p in mod.parameters())
                    y = y[0]
                    assert y.shape==(1,3,1024,1024) and y.isfinite().all()
                else:
                    assert x[0].device.type==device
                assert y.device.type==device and y.dtype==torch.float32
                hooks[name]=hooks.get(name,0)+1
        handle = torch.nn.modules.module.register_module_forward_hook(check)
        if mode in COMP:
            sys.argv = [str(entry),*args]
            runpy.run_path(str(entry),run_name='__main__')
        else:
            data['calls'] = run_script(entry,args,device,root=src,placement=placement)['calls']
        handle.remove()
        from PIL import Image
        image = np.array(Image.open(d/'sample/000000.png'))
        assert image.shape==(1024,1024,3) and image.std()>1 and hooks['Generator']==1
        data.update(layers=hooks,std=float(image.std()),sha256=sha(d/'sample/000000.png'))
    else:
        with context() as active:
            if key=='softmax':
                from softmax_kernel import softmax_kernel
                from probes import softmax
                data.update(softmax(softmax_kernel,device,sync))
            if key=='gemm':
                from matmul_kernel import matmul_kernel
                from probes import gemm
                data.update(gemm(matmul_kernel,device,sync))
            if key=='quant':
                import kernel
                import model
                from probes import quant
                data.update(quant(kernel,model,device,sync))
            if key=='fixed':
                from model import Generator
                generator = Generator(1024,512,8).eval()
                generator.load_state_dict(torch.load(CACHE/'ffhq.pt',map_location='cpu',weights_only=True)['g_ema'])
                generator.to(device)
                assert all(p.device.type==device for p in generator.parameters())
                z = torch.randn(1,512,generator=torch.Generator().manual_seed(108)).to(device)
                ms = []
                for i in range(7 if device=='mps' else 1):
                    if device=='mps':
                        sync()
                    start = time.perf_counter()
                    y = generator([z],randomize_noise=False)[0]
                    if device=='mps':
                        sync()
                    if i>=2:
                        ms.append(1000*(time.perf_counter()-start))
                    assert y.device.type==device and y.dtype==torch.float32 and y.isfinite().all()
                np.save(d/'result.npy',y.cpu().numpy())
                data.update(ms=ms,sha256=sha(d/'result.npy'),latent_sha256=hashlib.sha256(z.cpu().numpy()).hexdigest())
            if active:
                data['calls'] = dict(active.counts)
    if device=='mps':
        sync()
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    data['rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write(d/'result.json',data)


def launch(tag,key,mode):
    d = OUT/tag/key/mode
    d.mkdir(exist_ok=True,parents=True)
    if (d/'status.json').exists():
        return
    port = CACHE/'before' if tag=='before' else ROOT
    paths = [SOURCES[key],port,HERE]
    if mode in COMP:
        paths.insert(0,ROOT/'.cache/compare'/mode)
    env = dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,paths)),PORT=str(port),
               PYTHONNOUSERSITE='1',PYTORCH_ENABLE_MPS_FALLBACK='0',TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',
               TORCH_EXTENSIONS_DIR=str(d/'build'),OMP_NUM_THREADS='4',HF_HUB_OFFLINE='1')
    t = time.perf_counter()
    p = subprocess.run([sys.executable,'-B','-P',__file__,'worker',key,mode,d],
                       cwd=d,env=env,capture_output=True,text=True,timeout=240)
    row = dict(exit=p.returncode,wall_s=time.perf_counter()-t)
    (d/'stderr.log').write_text(p.stderr)
    (d/'stdout.log').write_text(p.stdout)
    if p.returncode:
        row['error']=(p.stderr.splitlines() or ['No stderr'])[-1][:160]
    else:
        row.update(json.loads((d/'result.json').read_bytes()))
    write(d/'status.json',row)
    print(tag,key,mode,row.get('error',row.get('calls')),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='worker':
        import torch
        with torch.inference_mode():
            worker(sys.argv[2],sys.argv[3],Path(sys.argv[4]))
    else:
        prepare()
        for spec in sys.argv[1:]:
            tag,keys,modes = spec.split(':')
            for key in keys.split(','):
                for mode in modes.split(','):
                    launch(tag,key,mode)
