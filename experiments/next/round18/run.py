"""Exercise the original entry points without changing source, weights or site-packages."""
import os,sys,subprocess,hashlib,json,time,collections,tarfile,resource,runpy
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
B=ROOT/'.cache/round18'
OUT=ROOT/'outputs/round18'
E=ROOT/'evidence/round18'
repos={'mb':'state-spaces/mamba','big':'NVIDIA/BigVGAN'}
hf={"voice":"nvidia/bigvgan_base_22khz_80band","lm":"state-spaces/mamba-130m","tok":"EleutherAI/gpt-neox-20b","other":"state-spaces/mamba-370m"}
cases=['voice','lm','other']
others=['mpsify','TorchDevice']
prompt='The capital of France is'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify():
    lock={'projects':{},'models':{},'files':{}}
    for k,repo in repos.items():
        rev=json.loads((B/(k+'.json')).read_text())['sha']
        lock['projects'][repo]=rev
        arc=B/(k+'.tgz')
        lock['files'][arc.name]=sha(arc)
        with tarfile.open(arc) as t:
            for f in sorted((B/k).rglob('*')):
                if f.suffix not in ['.py','.cu','.cpp','.h']:continue
                h=sha(f)
                assert h==hashlib.sha256(t.extractfile(repo.split('/')[-1]+'-'+rev+'/'+str(f.relative_to(B/k))).read()).hexdigest()
                lock['files'][str(f.relative_to(B))]=h
    for k,repo in hf.items():
        info=json.loads((B/(k+'.json')).read_text())
        lock['models'][repo]=info['sha']
        for f in sorted((B/('voice' if k=='voice' else repo)).glob('*')):
            record=next(v for v in info['siblings'] if v['rfilename']==f.name)
            h=sha(f)
            assert f.stat().st_size==record['size']
            if 'lfs' in record:assert h==record['lfs']['sha256']
            else:assert hashlib.sha1(b'blob '+str(record['size']).encode()+b'\0'+f.read_bytes()).hexdigest()==record['blobId']
            lock['files'][str(f.relative_to(B))]=h
    for p in sorted((B/'mels').glob('*.npy')):lock['files'][str(p.relative_to(B))]=sha(p)
    previous=json.loads((ROOT/'evidence/round15/competitors.json').read_text())
    lock['competitors']=previous['competitors']
    for k in others:
        tree=ROOT/'.cache/compare'/k
        assert sha(tree.with_suffix('.tgz'))==previous['archive_sha256'][k]
        with tarfile.open(tree.with_suffix('.tgz')) as t:
            for f in tree.rglob('*.py'):
                assert f.read_bytes()==t.extractfile(k+'-'+lock['competitors'][k]+'/'+str(f.relative_to(tree))).read()
    target=HERE/'lock.json'
    if target.exists():assert lock==json.loads(target.read_text())
    else:target.write_text(json.dumps(lock,indent=2)+'\n')
def project(k):return B/('big' if k=='voice' else 'mb')
def env(k,mode,group):
    paths=[project(k),B/'deps']
    if mode in others:paths.append(ROOT/'.cache/compare'/mode)
    elif mode not in ['torch','native']:paths.append(ROOT)
    v=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,paths)),PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',PYTORCH_ENABLE_MPS_FALLBACK='0',OMP_NUM_THREADS='4',VECLIB_MAXIMUM_THREADS='4',
        MPLBACKEND='Agg',MPLCONFIGDIR=str(B/'mpl'),NUMBA_CACHE_DIR=str(B/'numba'),TOKENIZERS_PARALLELISM='false')
    if group=='defaults':v.pop('PYTORCH_ENABLE_MPS_FALLBACK',None)
    return v
def worker(k,mode,group,path):
    start=time.perf_counter()
    if group=='defaults':__import__(mode)
    import torch,numpy as np
    torch.set_num_threads(4)
    sync=torch.mps.synchronize
    device='cpu' if mode=='torch' or group=='cpu' else 'mps'
    if device=='mps':assert torch.backends.mps.is_available()
    if mode in others:
        package=__import__(mode)
        assert Path(package.__file__).resolve().is_relative_to(ROOT/'.cache/compare'/mode)
    src=project(k)
    if k=='voice':
        entry=src/'inference_e2e.py'
        args=['--checkpoint_file',str(B/'voice/bigvgan_generator.pt'),'--input_mels_dir',str(B/'mels'),'--output_dir',str(path/'audio')]
        if mode!='torch':args.append('--use_cuda_kernel')
    else:
        entry=src/'benchmarks/benchmark_generation_mamba_simple.py'
        args=['--model-name',hf[k],'--prompt',prompt,'--genlen','8','--topk','1']
    seen=collections.Counter()
    logits=[]
    def check(t):
        assert t.device.type==device,(t.device,device)
        if t.is_floating_point():assert t.dtype==(torch.float32 if k=='voice' else torch.float16),(t.shape,t.dtype)
    def hook(m,x,y):
        name=type(m).__name__
        if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d,torch.nn.ConvTranspose1d)):
            check(m.weight);check(x[0]);check(y)
            seen[name]+=1
        if name=='Activation1d':
            check(x[0]);check(y);seen[name]+=1
        if name=='BigVGAN':
            check(x[0]);check(y)
            assert torch.isfinite(y).all()
            seen[name]+=1
        if name=='MambaLMHeadModel':
            check(x[0]);check(y.logits)
            seen[name]+=1
            logits.append(y.logits[:,-1].detach())
    h=torch.nn.modules.module.register_module_forward_hook(hook)
    if mode in ['source','dynamic']:
        from metalport.compat import run_script
        info=run_script(entry,args,device,root=src,placement=mode)
    else:
        sys.argv=[str(entry),*args]
        runpy.run_path(str(entry),run_name='__main__')
        info={}
    h.remove()
    if device=='mps':sync()
    if group!='defaults':assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    if k=='voice':assert seen['Activation1d'] and seen['BigVGAN']==2
    else:
        assert len(logits)==32
        a=torch.stack(logits).float().cpu().numpy().reshape(4,8,-1)
        assert np.isfinite(a).all() and np.array_equal(a,np.broadcast_to(a[0],a.shape))
        np.save(path/'logits.npy',a[0],allow_pickle=False)
    d=dict(device=device,torch=torch.__version__,placement=seen,routes=info.get('calls',{}),fallback=os.getenv('PYTORCH_ENABLE_MPS_FALLBACK'),
           rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,elapsed_s=time.perf_counter()-start)
    (path/'observed.json').write_text(json.dumps(d,indent=2))
def launch(k,mode,group):
    path=OUT/group/k/mode
    path.mkdir(parents=True,exist_ok=True)
    status=path/'status.json'
    if status.exists():return
    start=time.perf_counter()
    p=subprocess.run([sys.executable,'-B',__file__,'worker',k,mode,group,path],env=env(k,mode,group),cwd=B,capture_output=True,text=True)
    (path/'stderr.log').write_text(p.stderr)
    (path/'stdout.log').write_text(p.stdout)
    row=dict(exit=p.returncode,wall_s=time.perf_counter()-start)
    if p.returncode or not (path/'observed.json').exists():
        errs=[line for line in p.stderr.splitlines() if 'Error:' in line or 'Exception:' in line]
        row['error']=(errs or p.stderr.splitlines() or ['no placement evidence'])[-1][:220]
    else:row.update(json.loads((path/'observed.json').read_text()))
    status.write_text(json.dumps(row,indent=2))
    print(group,k,mode,row.get('error',row.get('placement')),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(*sys.argv[2:5],Path(sys.argv[5]))
    elif sys.argv[1]=='prepare':
        import numpy as np,torch
        (B/'mels').mkdir(exist_ok=True)
        for i in range(2):
            x=torch.load(ROOT/f'.cache/round15/mel/speech{i}.mel',map_location='cpu',weights_only=True)
            assert x.shape==(80,173) and x.isfinite().all()
            np.save(B/f'mels/speech{i}.npy',x.numpy(),allow_pickle=False)
        verify()
        for f in [B/'voice/bigvgan_generator.pt',*(B/'state-spaces').glob('*/pytorch_model.bin')]:
            assert not torch.serialization.get_unsafe_globals_in_checkpoint(f)
    else:
        verify()
        group=sys.argv[1]
        for k in sys.argv[2:] or cases:
            for mode in {'reference':['torch'],'other':others,'defaults':others,'cpu':['source']}.get(group,['source','dynamic']):
                launch(k,mode,group)
        verify()
