"""Pinned CLI trials, with a fresh process and working directory for each runtime."""
import sys, os, json, subprocess, hashlib, time, collections, resource, runpy, tarfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
B=ROOT/'.cache/round17'
OUT=ROOT/'outputs/round17'
E=ROOT/'evidence/round17'
repos={'s2':'mv-lab/swin2sr','uni':'autonomousvision/unimatch'}
weights={"flow":"https://s3.eu-central-1.amazonaws.com/avg-projects/unimatch/pretrained/gmflow-scale2-regrefine6-mixdata-train320x576-4e7b215d.pth","stereo":"https://s3.eu-central-1.amazonaws.com/avg-projects/unimatch/pretrained/gmstereo-scale2-regrefine3-resumeflowthings-middleburyfthighres-a82bec03.pth","s2":"https://github.com/mv-lab/swin2sr/releases/download/v0.0.1/Swin2SR_ClassicalSR_X2_64.pth"}
competitors=['mpsify','TorchDevice']
cases=['flow','stereo','s2']
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def project(k):return B/('s2' if k=='s2' else 'uni')
def verify():
    prev=json.loads((ROOT/'evidence/round15/competitors.json').read_text())
    d=dict(repos={},weights=weights,competitors=prev['competitors'],hashes={})
    for k,repo in repos.items():
        rev=json.loads((B/(k+'.json')).read_text())['sha']
        d['repos'][repo]=rev
        archive=B/(k+'.tgz')
        d['hashes'][archive.name]=sha(archive)
        with tarfile.open(archive) as t:
            for f in sorted((B/k).rglob('*')):
                if f.suffix not in ['.py','.png','.jpg']:continue
                if f.suffix!='.py' and not any(w in str(f) for w in ['Set5','flow-davis','stereo-middlebury']):continue
                h=sha(f)
                path=repo.split('/')[1]+'-'+rev+'/'+str(f.relative_to(B/k))
                assert hashlib.sha256(t.extractfile(path).read()).hexdigest()==h
                d['hashes'][str(f.relative_to(B))]=h
    for k in cases:
        p=B/(k+'.pth')
        d['hashes'][p.name]=sha(p)
        if k!='s2':assert d['hashes'][p.name].startswith(weights[k][-12:-4])
    for k in competitors:
        tree=ROOT/'.cache/compare'/k
        assert sha(tree.with_suffix('.tgz'))==prev['archive_sha256'][k]
        with tarfile.open(tree.with_suffix('.tgz')) as t:
            for f in tree.rglob('*.py'):
                assert f.read_bytes()==t.extractfile(k+'-'+prev['competitors'][k]+'/'+str(f.relative_to(tree))).read()
    lock=HERE/'lock.json'
    if lock.exists():assert json.loads(lock.read_text())==d
    else:lock.write_text(json.dumps(d,indent=2)+'\n')

def env(k,mode,defaults=False):
    paths=[project(k),B/'deps',ROOT/'.cache/round16/deps']
    if mode in competitors:paths.append(ROOT/'.cache/compare'/mode)
    elif mode not in ['cpu','native']:paths.append(ROOT)
    v=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,paths)),OMP_NUM_THREADS='4',VECLIB_MAXIMUM_THREADS='4',
           TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',PYTORCH_ENABLE_MPS_FALLBACK='0',MPLCONFIGDIR=str(B/'mpl'),MPLBACKEND='Agg',
           PYTHONDONTWRITEBYTECODE='1')
    if defaults:v.pop('PYTORCH_ENABLE_MPS_FALLBACK',None)
    return v

def command(k):
    p=project(k)
    if k=='s2':
        return p/'main_test_swin2sr.py',['--task','classical_sr','--scale','2','--training_patch_size','64',
            '--model_path',B/'s2.pth','--folder_lq',p/'testsets/Set5/LR_bicubic/X2','--folder_gt',p/'testsets/Set5/HR']
    stereo=k=='stereo'
    args=['--inference_dir',p/'demo'/('stereo-middlebury' if stereo else 'flow-davis'),'--output_path','pred',
          '--resume',B/(k+'.pth'),'--strict_resume','--padding_factor','32','--upsample_factor','4','--num_scales','2',
          '--attn_splits_list','2','8','--corr_radius_list','-1','4','--prop_radius_list','-1','1','--reg_refine',
          '--inference_size','320','480' if stereo else '576','--num_reg_refine','3' if stereo else '6']
    args+=['--attn_type','self_swin2d_cross_swin1d','--save_pfm_disp'] if stereo else ['--save_flo_flow']
    return p/('main_'+k+'.py'),args

def worker(k,mode,group):
    start=time.perf_counter()
    if group=='defaults':__import__(mode)
    import torch,numpy as np
    torch.set_num_threads(4)
    sync=torch.mps.synchronize
    target='cpu' if mode=='cpu' else 'mps'
    if target=='mps':assert torch.backends.mps.is_available()
    if mode in competitors:
        lib=__import__(mode)
        assert Path(lib.__file__).resolve().is_relative_to(ROOT/'.cache/compare'/mode)
    counts=collections.Counter()
    def check(t):
        if t.device.type!=target or t.dtype!=torch.float32:
            raise RuntimeError(f'Expected {target} FP32, observed {t.device} {t.dtype}')
    def observe(m,x,y):
        if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear)):
            check(m.weight);check(x[0]);check(y)
            counts[type(m).__name__]+=1
        if type(m).__name__ in ('Swin2SR','UniMatch'):
            for t in x:check(t)
            for t in m.parameters():check(t)
            out=y if k=='s2' else y['flow_preds'][-1]
            check(out)
            assert torch.isfinite(out).all()
            if mode=='cpu' and counts['passes']==(2 if k=='s2' else 0):
                np.savez('fixture.npz',*[t.cpu().numpy() for t in x])
            counts['passes']+=1
    h=torch.nn.modules.module.register_module_forward_hook(observe)
    path,args=command(k)
    args=list(map(str,args))
    if mode in ['source','dynamic']:
        from metalport.compat import run_script
        info=run_script(path,args,'mps',root=project(k),placement=mode)
    else:
        sys.argv=[str(path),*args]
        runpy.run_path(str(path),run_name='__main__')
        info={}
    h.remove()
    if target=='mps':sync()
    assert counts['passes']==dict(s2=5,flow=2,stereo=1)[k] and counts['Conv2d'] and counts['Linear']
    if group!='defaults':assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    rec=dict(placement=counts,device=target,torch=torch.__version__,fallback=os.getenv('PYTORCH_ENABLE_MPS_FALLBACK'),
             routes=info.get('calls',{}),rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,elapsed_s=time.perf_counter()-start)
    Path('observed.json').write_text(json.dumps(rec,indent=2))
def launch(k,mode,group):
    cwd=OUT/group/k/mode
    cwd.mkdir(parents=True,exist_ok=True)
    status=cwd/'status.json'
    if status.exists():return
    start=time.perf_counter()
    r=subprocess.run([sys.executable,'-B',__file__,'worker',k,mode,group],cwd=cwd,env=env(k,mode,group=='defaults'),capture_output=True,text=True)
    (cwd/'stdout.log').write_text(r.stdout)
    (cwd/'stderr.log').write_text(r.stderr)
    row=dict(exit=r.returncode,wall_s=time.perf_counter()-start)
    if r.returncode or not (cwd/'observed.json').exists():
        errors=[s for s in r.stderr.splitlines() if 'Error:' in s or 'Exception:' in s]
        row['error']=(errors or r.stderr.splitlines() or ['no observations'])[-1][:220]
    else:row.update(json.loads((cwd/'observed.json').read_text()))
    status.write_text(json.dumps(row,indent=2))
    print(group,k,mode,row.get('error',row.get('placement')),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(*sys.argv[2:])
    else:
        verify()
        for group in sys.argv[1:]:
            for k in cases:
                for mode in {'cpu':['cpu'],'initial':['source','dynamic'],'other':competitors,'defaults':competitors}[group]:
                    launch(k,mode,group)
        verify()
