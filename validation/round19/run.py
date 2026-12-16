"""Pinned upstream script and checkpoint tests. Launch from the repository root."""
from pathlib import Path
import collections, hashlib, json, os, resource, runpy, shutil, subprocess, sys, tarfile, time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
B = ROOT/'.cache/round19'
OUT = ROOT/'outputs/round19'
E = ROOT/'evidence/round19'
RELEASE = ROOT/'.cache/release-015/installed'
PINS = {'cuda': ('sniklaus/softmax-splatting','0d1e3c5a9748bb553ac00a4d35e35a3afbb60133'),
        'splat': ('sniklaus/softmax-splatting','1f3cdf3f645e063d14f48640ccb47086836cd4e1'),
        'vision': ('NVlabs/MambaVision','7860a506b2eb844eaaae676f08461ce8c3c26f43')}
models = {'tiny':'mamba_vision_T', 'tiny2':'mamba_vision_T2'}
pairs = ['RubberWhale','Grove2']
competitors = ['mpsify','TorchDevice']
def project(k):
    name,rev=PINS[k]
    return B/k/(name.split('/')[-1]+'-'+rev)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def prepare():
    lock={'sources':PINS,'sha256':{},'models':{}}
    files=lock['sha256']
    for k in PINS:
        arc=B/(k+'.tgz')
        files[arc.name]=sha(arc)
        with tarfile.open(arc) as t:
            for f in sorted(project(k).rglob('*.py')):
                assert f.read_bytes()==t.extractfile(str(f.relative_to(B/k))).read()
                files[str(f.relative_to(B))]=sha(f)
            if k=='cuda':
                for pair in pairs:
                    for i in ['10','10i11','11']:
                        f=project(k)/'middlebury'/pair/f'frame{i}.png'
                        assert f.read_bytes()==t.extractfile(str(f.relative_to(B/k))).read()
                        files[str(f.relative_to(B))]=sha(f)
                    dest=B/'data'/'inputs'
                    dest.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(f.parent/'frame10.png',dest/(pair+'.png'))
    for k in models:
        info=read(B/(k+'.json'))
        f=B/(k+'.pth.tar')
        item=next(r for r in info['siblings'] if r['rfilename'].endswith('.pth.tar'))
        assert sha(f)==item['lfs']['sha256']
        files[f.name]=sha(f)
        lock['models'][k]=[info['modelId'],info['sha'],item['rfilename']]
    wheel=next(B.glob('timm-1.0.15*.whl'))
    assert sha(wheel)==read(B/'timm.json')['urls'][0]['digests']['sha256']
    files[wheel.name]=sha(wheel)
    wheel=next(B.glob('timm-1.0.32*.whl'))
    assert sha(wheel)==read(B/'timm-alt.json')['urls'][0]['digests']['sha256']
    files[wheel.name]=sha(wheel)
    files['softsplat-lf']=sha(B/'softsplat-lf')
    cache=B/'torch/hub/checkpoints'
    cache.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(B/'softsplat-lf',cache/'softsplat-lf')
    prev=read(ROOT/'evidence/round15/competitors.json')
    lock['competitors']=prev['competitors']
    for mode in competitors:
        folder=ROOT/'.cache/compare'/mode
        arc=folder.with_suffix('.tgz')
        assert sha(arc)==prev['archive_sha256'][mode]
        with tarfile.open(arc) as t:
            for f in folder.rglob('*.py'):
                assert f.read_bytes()==t.extractfile(mode+'-'+lock['competitors'][mode]+'/'+str(f.relative_to(folder))).read()
    target=HERE/'lock.json'
    if target.exists():assert read(target)==json.loads(json.dumps(lock))
    else:write(target,lock)
def src(k):
    return project('vision')/'mambavision' if k in models else project(k)
def env(k,mode,group):
    paths=[src(k),B/('deps' if group in ('release','release_checked','release_valid','strict','scan','native') else 'alt')]
    if mode in competitors:paths.append(ROOT/'.cache/compare'/mode)
    paths.append(RELEASE if group.startswith('release') else ROOT)
    values=dict(os.environ, PYTHONPATH=os.pathsep.join(map(str,paths)), PYTHONNOUSERSITE='1',
                PYTORCH_ENABLE_MPS_FALLBACK='0', TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',
                TORCH_HOME=str(B/'torch'), HF_HUB_OFFLINE='1', TORCH_COMPILE_DISABLE='1',
                OMP_NUM_THREADS='4', VECLIB_MAXIMUM_THREADS='4', MPLCONFIGDIR=str(B/'mpl'))
    if group=='defaults':
        assert mode in competitors
        values.pop('PYTORCH_ENABLE_MPS_FALLBACK',None)
    if group in ('compiler','plain'):
        values.pop('TORCH_COMPILE_DISABLE',None)
        values['TORCHINDUCTOR_CACHE_DIR']=str(B/'inductor')
    return values
def command(k,out,pair,group):
    if k in models:
        return src(k)/'validate.py',['--model',models[k],'--checkpoint',str(B/(k+'.pth.tar')),
                  '--data-dir',str(B/'data'),'--no-prefetcher','--workers','1' if group in ('release_valid','scan') else '0','--batch-size','1']
    d=project('cuda')/'middlebury'/pair
    return src(k)/'run.py',['--one',str(d/'frame10.png'),'--two',str(d/'frame11.png'),'--out',str(out/'frame.png')]
def worker(k,mode,group,out,pair):
    if group=='defaults':
        __import__(mode)
        write(out/'defaults.json',dict(fallback=os.getenv('PYTORCH_ENABLE_MPS_FALLBACK')))
    import torch, numpy as np
    torch.set_num_threads(4)
    torch.manual_seed(108)
    if k in models and group not in ('release','plain'):
        # Only the two hash-checked official training checkpoints carry this metadata.
        import argparse
        checkpoint=B/(k+'.pth.tar')
        assert sha(checkpoint)==read(HERE/'lock.json')['sha256'][checkpoint.name]
        assert torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint)==['argparse.Namespace']
        torch.serialization.add_safe_globals([argparse.Namespace])
    sync=torch.mps.synchronize
    device='cpu' if mode=='cpu' else 'mps'
    if device=='mps':assert torch.backends.mps.is_available()
    entry,args=command(k,out,pair,group)
    counts=collections.Counter()
    outputs=[]
    def check(t):
        assert t.device.type==device and t.dtype==torch.float32,(t.shape,t.device,t.dtype)
    def hook(m,x,y):
        name=type(m).__name__
        if name in ('Conv2d','Linear','MambaVisionMixer','MambaVision','Network'):
            check(x[0])
            if name in ('Conv2d','Linear'):check(m.weight)
            if name=='Network':check(x[1]);y=y[0]
            check(y)
            counts[name]+=1
            if name in ('MambaVision','Network'):outputs.append(y.detach())
    h=torch.nn.modules.module.register_module_forward_hook(hook)
    if mode in competitors:
        lib=__import__(mode)
        assert Path(lib.__file__).resolve().is_relative_to(ROOT/'.cache/compare'/mode)
        sys.argv=[str(entry)]+args
        runpy.run_path(str(entry),run_name='__main__')
        info={}
    else:
        import metalport
        assert Path(metalport.__file__).resolve().parent==(RELEASE if group.startswith('release') else ROOT)/'metalport'
        from metalport.compat import run_script
        info=run_script(entry,args,device,root=src(k),placement='source' if mode=='cpu' else mode,
                        tune_metal=group=='tuned')
    h.remove()
    if device=='mps':sync()
    if group!='defaults':assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert len(outputs)==(3 if k in models else 1) and counts['Conv2d']
    if k in models:assert counts['MambaVisionMixer'] and counts['Linear']
    a=torch.cat(outputs[1:] if k in models else outputs).cpu().numpy()
    assert np.isfinite(a).all()
    np.save(out/'result.npy',a,allow_pickle=False)
    write(out/'observed.json',dict(device=device,torch=torch.__version__,shape=list(a.shape),layers=counts,
          calls=info.get('calls',{}),rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          fallback=os.getenv('PYTORCH_ENABLE_MPS_FALLBACK'),sha256=sha(out/'result.npy')))
def launch(k,mode,group,pair):
    out=OUT/group/k/(pair if k not in models else 'inputs')/mode
    out.mkdir(parents=True,exist_ok=True)
    if (out/'status.json').exists():return
    start=time.perf_counter()
    p=subprocess.run([sys.executable,'-B','-P',__file__,'worker',k,mode,group,out,pair],cwd=src(k),
                     env=env(k,mode,group),capture_output=True,text=True,timeout=180)
    for name in ('stdout','stderr'):(out/(name+'.log')).write_text(getattr(p,name))
    row=dict(exit=p.returncode,wall_s=time.perf_counter()-start)
    if p.returncode==0 and (out/'observed.json').exists():row.update(read(out/'observed.json'))
    else:row['error']=(p.stderr.splitlines() or ['no output'])[-1][:150]
    write(out/'status.json',row)
    print(group,k,pair,mode,row.get('error',row.get('shape')),flush=True)
if __name__=='__main__':
    if sys.argv[1:2]==['worker']:worker(*sys.argv[2:5],Path(sys.argv[5]),sys.argv[6])
    else:
        prepare()
        for spec in sys.argv[1:]:
            group,ks,modes,*extra=spec.split(':')
            for k in ks.split(','):
                for mode in modes.split(','):launch(k,mode,group,extra[0] if extra else pairs[0])
