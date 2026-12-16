"""Replay unchanged CLI scripts. Never change the local torch installation."""
import collections, hashlib, json, os, resource, runpy, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
B=ROOT/'.cache/round16'
OUT=ROOT/'outputs/round16'
E=ROOT/'evidence/round16'
entry={'yolo':'tools/demo.py','sam':'scripts/amg.py','swin':'main_test_swinir.py'}
repos={'yolo':'Megvii-BaseDetection/YOLOX','sam':'facebookresearch/segment-anything','swin':'JingyunLiang/SwinIR'}
competitors=['mpsify','TorchDevice']
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def lock():
    inputs=[B/'yolo/assets/dog.jpg',*(B/'swin/testsets/Set5/HR').glob('*.png'),*(B/'swin/testsets/Set5/LR_bicubic/X2').glob('*.png')]
    for k in entry:inputs.extend([B/(k+'.pth'),B/(k+'.tgz'),*(B/k).rglob('*.py')])
    d={'revisions':{repos[k]:json.loads((B/(k+'.json')).read_text())['sha'] for k in entry},
       'sha256':{str(f.relative_to(B)):sha(f) for f in sorted(inputs)}}
    path=HERE/'lock.json'
    if path.exists():assert d==json.loads(path.read_text())
    else:path.write_text(json.dumps(d,indent=2)+'\n')

def env(k,mode):
    paths=[B/k,B/'deps']
    if mode in competitors:paths.append(ROOT/'.cache/compare'/mode)
    if mode in ['dynamic','source']:paths.append(ROOT)
    return dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,paths)),OMP_NUM_THREADS='4',VECLIB_MAXIMUM_THREADS='4',
        PYTHONDONTWRITEBYTECODE='1',TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',PYTORCH_ENABLE_MPS_FALLBACK='0',
        MPLCONFIGDIR=str(B/'mpl'),MPLBACKEND='Agg')

def worker(k,mode,dest):
    start=time.perf_counter()
    defaults=dest.parents[1].name=='defaults'
    if defaults:
        assert mode in competitors
        __import__(mode)
    import torch, numpy as np
    torch.set_num_threads(4)
    sync=torch.mps.synchronize
    target='cpu' if mode=='cpu' else 'mps'
    if target=='mps':assert torch.backends.mps.is_available()
    if mode in competitors:
        package=__import__(mode)
        assert Path(package.__file__).resolve().is_relative_to(ROOT/'.cache/compare'/mode)
    inp=B/'yolo/assets/dog.jpg'
    weights=B/(k+'.pth')
    src=B/k
    path=src/entry[k]
    if k=='sam':
        args=['--input',inp,'--output',dest/'masks','--model-type','vit_b','--checkpoint',weights,
              '--points-per-side','4','--points-per-batch','4']
        if mode in ['native','cpu']:args+=['--device',target]
    elif k=='yolo':
        args=['video','-f',src/'exps/default/yolox_s.py','-c',weights,'--path',B/'dog.avi','--conf','0.3','--nms','0.45',
            '--tsize','640','--device','cpu' if mode=='cpu' else 'gpu','--save_result']
    else:
        args=['--task','lightweight_sr','--scale','2','--model_path',weights,'--folder_lq',src/'testsets/Set5/LR_bicubic/X2',
              '--folder_gt',src/'testsets/Set5/HR']
    args=list(map(str,args))
    seen=collections.Counter()
    def check(t):
        if t.device.type!=target or t.dtype!=torch.float32:
            raise RuntimeError(f'Placement mismatch {t.device} {t.dtype}, expected {target} FP32')
    def hook(m,x,y):
        # YOLOX profiles a separate 64x64 CPU copy before loading the checkpoint.
        if k=='yolo' and m.__class__.__name__=='YOLOX' and x[0].shape[-1]==640:
            check(x[0]);check(y)
            for w in m.parameters():check(w)
            assert list(y.shape)==[1,8400,85]
            np.save(dest/'raw.npy',y.detach().cpu().numpy(),allow_pickle=False)
            seen['YOLOX']+=1
        if isinstance(m,(torch.nn.Linear,torch.nn.Conv2d,torch.nn.ConvTranspose2d)):
            if k=='yolo' and not m.training and x[0].device.type=='cpu' and target=='mps':
                seen['profile_or_cpu']+=1
                return
            check(m.weight);check(x[0]);check(y)
            seen[type(m).__name__]+=1
        if m.__class__.__name__ in ['ImageEncoderViT','MaskDecoder','SwinIR']:
            for t in (y if isinstance(y,tuple) else [y]):check(t)
            seen[type(m).__name__]+=1
    h=torch.nn.modules.module.register_module_forward_hook(hook)
    if mode in ['source','dynamic']:
        from metalport.compat import run_script
        info=run_script(path,args,target,root=src,placement=mode,
                        exact_fp32_inputs=(k=='sam' and dest.parents[1].name!='initial'))
    else:
        info={}
        sys.argv=[str(path),*args]
        runpy.run_path(str(path),run_name='__main__')
    h.remove()
    if target=='mps':sync()
    if not defaults:assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert seen['Conv2d']>0 and seen[{'swin':'SwinIR','yolo':'YOLOX','sam':'ImageEncoderViT'}[k]]=={'swin':5,'yolo':1,'sam':1}[k]
    if k=='sam':assert seen['MaskDecoder']==4
    obs=dict(device=target,version=torch.__version__,placement=seen,routes=info.get('calls',{}),
        rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,elapsed_s=time.perf_counter()-start,
        fallback=os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK'))
    (dest/'observed.json').write_text(json.dumps(obs,indent=2))

def launch(group,k,mode):
    dest=OUT/group/k/mode
    dest.mkdir(parents=True,exist_ok=True)
    status=dest/'status.json'
    if status.exists():return
    start=time.perf_counter()
    environment=env(k,mode)
    if group=='defaults':environment.pop('PYTORCH_ENABLE_MPS_FALLBACK',None)
    p=subprocess.run([sys.executable,'-B',__file__,'worker',k,mode,dest],env=environment,cwd=dest,capture_output=True,text=True,timeout=240)
    (dest/'stderr.log').write_text(p.stderr)
    (dest/'stdout.log').write_text(p.stdout)
    row=dict(exit=p.returncode,wall_s=time.perf_counter()-start)
    if p.returncode:
        errors=[s for s in p.stderr.splitlines() if 'Error:' in s or 'Exception:' in s]
        row['error']=(errors or p.stderr.splitlines() or ['no traceback'])[-1][:240]
    else:row.update(json.loads((dest/'observed.json').read_text()))
    status.write_text(json.dumps(row,indent=2))
    print(group,k,mode,row.get('error',row.get('placement')),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(sys.argv[2],sys.argv[3],Path(sys.argv[4]))
    else:
        lock()
        group=sys.argv[1]
        for k in sys.argv[2:] or entry:
            modes={'cpu':['cpu'],'initial':['source','dynamic'],'final':['source','dynamic'],'defaults':competitors,
                   'other':competitors+(['native'] if k=='sam' else [])}[group]
            for mode in modes:launch(group,k,mode)
        lock()
