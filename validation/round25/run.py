"""Replay RAFT-Stereo without changing any upstream module or checkpoint."""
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

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT/'.cache/next'
OUT = ROOT/'outputs/round25'
LOCK = json.loads((ROOT/'experiments/next/bench/lock.json').read_bytes())
PINS = json.loads((ROOT/'evidence/round15/competitors.json').read_bytes())
COMP = PINS['competitors']


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify():
    for key,h in LOCK['files'].items():
        if key.startswith(('raft/','cones/','raftstereo-middlebury')):
            assert sha(CACHE/key)==h
    with tarfile.open(CACHE/'raft.tgz') as t:
        for p in (CACHE/'raft').rglob('*'):
            if p.suffix in ('.py','.cu','.cpp'):
                assert t.extractfile('RAFT-Stereo-'+LOCK['commits']['raft']+'/'+str(p.relative_to(CACHE/'raft'))).read()==p.read_bytes()
    for name,commit in COMP.items():
        path=ROOT/'.cache/compare'/name
        arc=path.with_suffix('.tgz')
        assert sha(arc)==PINS['archive_sha256'][name]
        with tarfile.open(arc) as t:
            for f in path.rglob('*.py'):
                assert t.extractfile(name+'-'+commit+'/'+str(f.relative_to(path))).read()==f.read_bytes()


def worker(mode,impl,dest):
    if mode in COMP and 'shimfirst' in dest.parts:
        assert 'torch' not in sys.modules
        __import__(mode)
    import numpy as np
    import torch
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    cpu=mode=='cpu'
    device='cpu' if cpu else 'mps'
    sync=(lambda:None) if cpu else torch.mps.synchronize
    sync()
    sys.path.insert(0,str(Path.cwd()))
    if mode in COMP:
        module=__import__(mode)
        assert Path(module.__file__).resolve().is_relative_to(ROOT/'.cache/compare'/mode)
    else:
        import metalport
        from metalport.compat import run_script
        assert Path(metalport.__file__).resolve().parent==Path(os.environ['RUNTIME'])/'metalport'
    observed=Counter()
    captured=[]
    def hook(mod,inputs,result):
        if isinstance(mod,torch.nn.Conv2d):
            assert all(t.device.type==device and t.dtype==torch.float32 for t in (inputs[0],mod.weight,result))
            observed['conv']+=1
        if type(mod).__name__=='RAFTStereo':
            assert all(p.device.type==device for p in mod.parameters())
            assert all(t.device.type==device and t.dtype==torch.float32 for t in (*inputs,*result))
            captured.append((mod,inputs,result))
    handle=torch.nn.modules.module.register_module_forward_hook(hook)
    args=list(map(str,['demo.py','--restore_ckpt',CACHE/'raftstereo-middlebury.pth','--corr_implementation',impl,
        '--save_numpy','-l',CACHE/'cones/im2.png','-r',CACHE/'cones/im6.png','--output_directory',dest]))
    placement='dynamic' if mode=='dynamic' else 'source'
    if mode in COMP:
        sys.argv=args
        runpy.run_path(args[0],run_name='__main__')
        info={}
    else:
        info=run_script(args[0],args[1:],device,placement=placement)
    sync()
    handle.remove()
    (model,inputs,first),=captured
    assert observed['conv']==634 and np.isfinite(np.load(dest/'cones.npy')).all()
    calls=info.get('calls',{})
    if mode in ('source','dynamic') and impl=='reg_cuda':
        assert calls.get('corr_sample1d/torch' if 'gather' in str(dest) or 'r1' in dest.parts else 'corr_sample1d/metal')==128,calls
    ms=[]
    if not cpu:
        with (metalport.enable(device,root=Path.cwd(),placement=placement) if mode not in COMP else nullcontext()), torch.inference_mode():
            for i in range(5):
                sync()
                start=time.perf_counter()
                y=model(*inputs,iters=32,test_mode=True)
                sync()
                if i:
                    ms.append((time.perf_counter()-start)*1000)
                torch.testing.assert_close(y,first,rtol=1e-5,atol=1e-5)
    row=dict(mode=mode,impl=impl,torch=torch.__version__,device=device,fallback='0',calls=calls,
             observed=dict(observed),ms=ms,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             sha256=sha(dest/'cones.npy'))
    (dest/'run.json').write_text(json.dumps(row,indent=2)+'\n')


def launch(tag,mode,impl):
    dest=OUT/tag/mode/impl
    if (dest/'status.json').exists():
        return
    dest.mkdir(parents=True,exist_ok=True)
    runtime=(ROOT/'.cache/round25/contracted' if tag in ('m0','m1','m2') else
             ROOT/'.cache/round25/gather' if tag.startswith('gather') or tag=='r1' else
             ROOT/'.cache/round25/before' if mode=='before' else
             ROOT/'.cache/compare'/mode if mode in COMP else ROOT)
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,[runtime,CACHE/'deps'])),RUNTIME=str(runtime),
             PYTORCH_ENABLE_MPS_FALLBACK='0',TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',MPLBACKEND='Agg',
             OMP_NUM_THREADS='4',PYTHONNOUSERSITE='1',MPLCONFIGDIR=str(CACHE/'mpl'),VECLIB_MAXIMUM_THREADS='4')
    start=time.perf_counter()
    proc=subprocess.run([sys.executable,'-B','-P',__file__,'worker',mode,impl,dest],cwd=CACHE/'raft',
                        env=env,capture_output=True,text=True,timeout=180)
    row=dict(exit=proc.returncode,wall_s=time.perf_counter()-start)
    for stream in ('stderr','stdout'):
        (dest/(stream+'.log')).write_text(getattr(proc,stream))
    if proc.returncode:
        row['error']=proc.stderr.strip().splitlines()[-1][:180]
    else:
        row.update(json.loads((dest/'run.json').read_bytes()))
    (dest/'status.json').write_text(json.dumps(row,indent=2)+'\n')
    print(tag,mode,impl,row.get('error',row.get('ms')),flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['worker']:
        worker(*sys.argv[2:4],Path(sys.argv[4]))
    else:
        verify()
        for spec in sys.argv[1:]:
            launch(*spec.split(':'))
        verify()
