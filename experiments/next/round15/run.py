"""Run upstream CLIs in separate processes and verify actual operator placement."""
import os,sys,hashlib,json,shutil,subprocess,time,runpy,resource,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
B=ROOT/'.cache/round15'
OUT=ROOT/'outputs/round15'
models={'melgan':('melgan','inference.py'),'dce':('Zero-DCE/Zero-DCE_code','lowlight_test.py'),
        'rvm':('RVM','inference.py'),'retina':('Pytorch_Retinaface','detect.py')}
competitors=('mpsify','TorchDevice')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def worker():
    start=time.perf_counter()
    name,mode,device,dest=sys.argv[2:6]
    dest=Path(dest)
    if mode in competitors and dest.parents[1].name=='defaults':
        __import__(mode)
    import torch
    import numpy as np
    torch.set_num_threads(4)
    if device=='mps':assert torch.backends.mps.is_available() and (dest.parents[1].name=='defaults' or os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0')
    sys.path.insert(0,str(Path.cwd()))
    sync=torch.mps.synchronize
    if mode in competitors:
        package=__import__(mode)
        assert Path(package.__file__).resolve().is_relative_to(ROOT/'.cache/compare'/mode)
    calls=collections.Counter()
    def check(ts):
        for t in ts:
            if t is not None and t.device.type!=device:raise RuntimeError('wrong tensor placement '+str(t.device))
    def hook(m,x,y):
        if isinstance(m,(torch.nn.Conv1d,torch.nn.ConvTranspose1d,torch.nn.Conv2d,torch.nn.Linear)):
            check([m.weight,x[0],y]);calls[type(m).__name__+'/'+str(y.dtype)]+=1
        if name=='retina' and m.__class__.__name__=='RetinaFace':
            check([x[0],*y])
            if 'detector' not in calls:np.savez(dest/'prediction.npz',*[v.detach().cpu().numpy() for v in y])
            calls['detector']+=1
        if name=='rvm' and isinstance(m,torch.jit.ScriptModule):
            check([*x[:5],*y])
            calls['script_batches']+=1
            calls['frames']+=x[0].shape[1]
            if not calls['constants']:
                weights=[n.output().toIValue() for n in m.graph.nodes() if n.kind()=='prim::Constant' and n.output().type().kind()=='TensorType']
                weights=[w for w in weights if w.ndim>=2]
                check(weights);calls['constants']=len(weights)
    h=torch.nn.modules.module.register_module_forward_hook(hook)
    argv=sys.argv[6:]
    if mode=='native' or mode in competitors:
        sys.argv=argv;runpy.run_path(argv[0],run_name='__main__');info={}
    else:
        from metalport.compat import run_script
        info=run_script(argv[0],argv[1:],device,placement=mode)
    if device=='mps':sync()
    h.remove()
    assert sum(calls.values()) and (name!='rvm' or (calls['frames']==12 and calls['constants']>0))
    assert name!='retina' or calls['detector']==100
    row=dict(torch=torch.__version__,device=device,mode=mode,placement=dict(calls),
             seconds=time.perf_counter()-start,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             fallback=os.getenv('PYTORCH_ENABLE_MPS_FALLBACK'),routes=info.get('calls',{}))
    (dest/'observed.json').write_text(json.dumps(row,indent=2))
def launch(name,tag,mode,device):
    dest=OUT/tag/name/(mode+'-'+device)
    if (dest/'status.json').exists():return
    dest.mkdir(parents=True,exist_ok=True)
    source,entry=models[name]
    cwd=dest/'project'
    src=B/source
    shutil.copytree(src,cwd,ignore=shutil.ignore_patterns('data') if name=='dce' else None,dirs_exist_ok=True)
    args=[entry]
    if name=='dce':
        for folder in ['DICM','LIME']:
            target=cwd/'data/test_data'/folder
            target.mkdir(parents=True,exist_ok=True)
            for f in sorted((src/'data/test_data'/folder).glob('*'))[:3]:shutil.copyfile(f,target/f.name)
    if name=='melgan':
        shutil.copytree(B/'mel',dest/'audio',dirs_exist_ok=True)
        args+=['-p',B/'melgan.pt','-c','config/default.yaml','-i',dest/'audio']
    if name=='retina':
        args+=['--network','mobile0.25','-m','weights/Alignment_RetinaFace.pth']
        if mode=='native' and device=='cpu':args+=['--cpu']
    if name=='rvm':
        args+=['--variant','mobilenetv3','--checkpoint',B/'rvm.pth','--device',device if mode=='native' else 'cuda',
               '--input-source',B/'frames','--output-type','png_sequence','--output-alpha',dest/'alpha',
               '--output-foreground',dest/'foreground','--seq-chunk','3','--disable-progress']
    paths=[B/'deps']
    if mode in competitors:paths.append(ROOT/'.cache/compare'/mode)
    elif mode!='native':paths.append(B/'released' if tag=='release' else ROOT)
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,paths)),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',
             TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',PYTORCH_ENABLE_MPS_FALLBACK='0',MPLCONFIGDIR=str(B/'mpl'),MPLBACKEND='Agg')
    if tag=='defaults':env.pop('PYTORCH_ENABLE_MPS_FALLBACK',None)
    start=time.perf_counter()
    r=subprocess.run([sys.executable,'-B',__file__,'worker',name,mode,device,dest,*args],cwd=cwd,env=env,capture_output=True,text=True)
    row={'exit':r.returncode,'wall':time.perf_counter()-start}
    for f in src.rglob('*.py'):assert sha(f)==sha(cwd/f.relative_to(src))
    for k,v in [('stdout',r.stdout),('stderr',r.stderr)]:(dest/(k+'.log')).write_text(v)
    if r.returncode:row['error']=r.stderr.strip().splitlines()[-1][:180] if r.stderr else 'aborted'
    (dest/'status.json').write_text(json.dumps(row,indent=2))
    print(name,tag,mode,device,row,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='worker':worker()
    else:
        tag=sys.argv[1]
        for name in sys.argv[3:] or models:
            if sys.argv[2]=='others':
                for mode in competitors+(('native',) if name=='rvm' and tag!='defaults' else ()):
                    launch(name,tag,mode,'mps')
                continue
            for mode,device in ([('native' if name in ('retina','rvm') else 'dynamic','cpu')] if sys.argv[2]=='cpu' else [('dynamic','mps'),('source','mps')]):
                launch(name,tag,mode,device)
