"""Local replay of the three pinned unmodified demos, one fresh process per path."""
from pathlib import Path
import argparse,hashlib,json,os,sys,subprocess,shutil,time,resource,runpy,collections
here=Path(__file__).resolve().parent
root=here.parents[2]
base=root/'.cache/next'
logs=root/'outputs/next'
lock=json.loads((here/'lock.json').read_text())

def verify():
    for k,h in lock['files'].items():
        with (base/k).open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==h,k

def worker():
    start=time.perf_counter()
    name,mode,device=sys.argv[2:5]
    dest=Path(sys.argv[5])
    import torch
    sync=torch.mps.synchronize if device=='mps' else lambda:None
    if device=='mps':
        assert torch.backends.mps.is_available() and os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
        sync()
    if name=='craft' and not mode.endswith('-stock'):
        from legacy_vgg import load
        load(base/'legacy')
    if mode in ('TorchDevice','mpsify'):
        __import__(mode)
    args=sys.argv[6:]
    sys.path.insert(0,str(Path.cwd()))
    observed=collections.Counter()
    def forward(module,inputs,output):
        if not isinstance(module,(torch.nn.Linear,torch.nn.Conv2d,torch.nn.ConvTranspose2d,torch.nn.Embedding)):return
        if not all(t.device.type==device for t in (inputs[0],module.weight,output)):
            raise ValueError('wrong input, weight or output device')
        observed[type(module).__name__+'/'+str(output.dtype)]+=1
    handle=torch.nn.modules.module.register_module_forward_hook(forward)
    info={}
    if mode.startswith(('release','next')):
        from metalport.compat import run_script
        placement='source' if 'source' in mode else 'dynamic'
        info=run_script(args[0],args[1:],device,placement=placement)
    else:
        sys.argv=args
        runpy.run_path(args[0],run_name='__main__')
    handle.remove()
    sync()
    assert observed
    record=dict(name=name,mode=mode,device=device,torch=torch.__version__,layers=dict(observed),
                fallback=os.getenv('PYTORCH_ENABLE_MPS_FALLBACK'),calls=info.get('calls',{}),
                seconds=time.perf_counter()-start,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (dest/'run.json').write_text(json.dumps(record,indent=2))

def launch(name,mode,device,tag):
    dest=logs/tag/name/(mode+'-'+device)
    if (dest/'status.json').exists():return
    dest.mkdir(exist_ok=False,parents=True)
    cwd=base/name
    paths=[base/'deps']
    if mode.startswith('release'):paths.append(base/'released')
    elif mode.startswith('next'):paths.append(root)
    elif mode in ('TorchDevice','mpsify'):paths.append(root/'.cache/compare'/mode)
    if name=='raft':
        args=['demo.py','--restore_ckpt',base/'raftstereo-middlebury.pth','--corr_implementation','reg','--save_numpy',
              '-l',base/'cones/im2.png','-r',base/'cones/im6.png','--output_directory',dest]
        expected=dest/'cones.npy'
    elif name=='rest':
        paths.append(cwd)
        cwd=cwd/'Motion_Deblurring'
        args=['test.py','--input_dir',base/'blur','--weights',base/'motion_deblurring.pth','--result_dir',dest]
        expected=dest/'GoPro/portrait.png'
    elif name=='craft':
        shutil.copytree(cwd,dest/'project')
        cwd=dest/'project'
        args=['test.py','--trained_model',base/'craft_mlt_25k.pth','--test_folder',base/'text']
        if mode=='native':args+=['--cuda','false']
        expected=cwd/'result/res_english.txt'
    else:raise ValueError(name)
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,paths)),PYTHONDONTWRITEBYTECODE='1',
             PYTORCH_ENABLE_MPS_FALLBACK='0',TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',MPLBACKEND='Agg',
             MPLCONFIGDIR=str(base/'mpl'),OMP_NUM_THREADS='4',VECLIB_MAXIMUM_THREADS='4')
    cmd=[sys.executable,'-B',__file__,'worker',name,mode,device,dest,*args]
    t0=time.perf_counter()
    p=subprocess.run(cmd,cwd=cwd,env=env,text=True,capture_output=True)
    status=dict(exit=p.returncode,wall_s=time.perf_counter()-t0,output=expected.is_file() and expected.stat().st_size>0)
    (dest/'stdout.log').write_text(p.stdout)
    (dest/'stderr.log').write_text(p.stderr)
    if p.returncode:
        status['exception']=p.stderr.strip().splitlines()[-1][:300] if p.stderr else 'aborted'
    (dest/'status.json').write_text(json.dumps(status,indent=2))
    print(tag,name,mode,device,status,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='worker': worker()
    else:
        verify()
        for case in sys.argv[2:]:
            launch(*case.split(':'),sys.argv[1])
        verify()
