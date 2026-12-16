"""Compare synchronized FP32 forwards in isolated processes with active runtime patches."""
from contextlib import nullcontext
from run import OUT,ROOT,B,models,sys,os,time,sha,json,subprocess,resource,competitors
import statistics,hashlib,tarfile
from pathlib import Path
from resident import fixture
root=OUT/'compete'
evidence=ROOT/'evidence/round15'
modes=['native','source','mpsify','dynamic','TorchDevice']
pins={'mpsify':'3514a37cbecaf533e663fd4926306c1afc80ebc5','TorchDevice':'8314b79d78822817e3db2931bdd035d1526296cc'}

def verify():
    for name,pin in pins.items():
        tree=ROOT/'.cache/compare'/name
        with tarfile.open(tree.with_suffix('.tgz')) as archive:
            for f in tree.rglob('*.py'):
                assert f.read_bytes()==archive.extractfile(name+'-'+pin+'/'+str(f.relative_to(tree))).read()
    lock=json.loads(Path(__file__).with_name('lock.json').read_text())
    for f,h in lock['files'].items():assert sha(B/f)==h
    for repo,d in lock['projects'].items():
        base=B/('RVM' if repo.startswith('PeterL1n') else repo.split('/')[1])
        for f,h in d['python'].items():assert sha(base/f)==h

def worker(key,mode,dest):
    case=key
    key=case.split('_')[0]
    start=time.perf_counter()
    import torch,numpy as np
    sync=torch.mps.synchronize
    assert torch.backends.mps.is_available() and os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    sync()
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    sys.path.insert(0,str(Path.cwd()))
    ctx=nullcontext()
    if mode in competitors:
        package=__import__(mode)
        assert Path(package.__file__).resolve().is_relative_to(ROOT/'.cache/compare'/mode)
    if mode in ('dynamic','source'):
        import metalport
        from metalport.placement import place
        ctx=metalport.enable('mps',root=Path.cwd(),placement=mode)
    def move(x):
        if mode=='native':return x.to('mps')
        if mode=='source':return place(x.cuda)
        return x.cuda()
    def fp(t):
        assert t.device.type=='mps' and t.dtype==torch.float32, (t.device,t.dtype)
    def digest(y):
        a=y.detach().cpu().numpy()
        assert np.isfinite(a).all()
        return hashlib.sha256(a.tobytes()).hexdigest()
    with ctx:
        model,x,call=fixture(key,cpu_mean=case=='retina_cpu')
        x=move(x)
        fp(x)
        net=move(model)
        weights=list(net.parameters())
        assert weights
        for p in weights:fp(p)
        frozen=0
        if case=='rvm':
            net=torch.jit.freeze(torch.jit.script(net))
            for n in net.graph.nodes():
                if n.kind()=='prim::Constant' and n.output().type().kind()=='TensorType':
                    w=n.output().toIValue()
                    if w.ndim>=2:
                        fp(w); frozen+=1
            assert frozen>0
        sync()
        setup=time.perf_counter()-start
        def output(y):
            if torch.is_tensor(y):y=[y]
            for t in y:
                if key=='melgan':assert t.is_mps and t.dtype==torch.int16
                else:fp(t)
            return [digest(t) for t in y]
        seen=[]
        def check(m,inputs,y):
            if isinstance(m,(torch.nn.Conv2d,torch.nn.Conv1d,torch.nn.ConvTranspose1d,torch.nn.Linear)):
                fp(inputs[0]);fp(m.weight);fp(y);seen.append(type(m).__name__)
            if key=='rvm' and isinstance(m,torch.jit.ScriptModule):
                for t in [*inputs[:5],*y]:
                    if t is not None:fp(t)
                seen.append('script')
        hook=torch.nn.modules.module.register_module_forward_hook(check)
        first=call(net,x)
        sync()
        hook.remove()
        assert seen
        initial=output(first)
        del first
        for _ in range(3):
            y=call(net,x)
            sync()
        samples=[]
        for _ in range(12):
            sync()
            start=time.perf_counter()
            y=call(net,x)
            sync()
            samples.append((time.perf_counter()-start)*1000)
        last=output(y)
        assert initial==last and os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
        result=dict(shape=list(x.shape),dtype=str(x.dtype),input_hash=digest(x),output_hashes=last,
                    layers=len(seen),script_constants=frozen,setup_s=setup,median_ms=statistics.median(samples),
                    samples_ms=samples,torch=torch.__version__,fallback='0',rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    dest.write_text(json.dumps(result,indent=2,allow_nan=False))

def launch(key,mode,i):
    dest=root/f'{key}-{i}-{mode}.json'
    if dest.exists():return
    paths=[B/'deps']
    if mode in competitors:paths.append(ROOT/'.cache/compare'/mode)
    elif mode in ('source','dynamic'):paths.append(ROOT)
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,paths)),OMP_NUM_THREADS='4',VECLIB_MAXIMUM_THREADS='4',
             TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',PYTORCH_ENABLE_MPS_FALLBACK='0',MPLCONFIGDIR=str(B/'mpl'),MPLBACKEND='Agg')
    started=time.perf_counter()
    r=subprocess.run([sys.executable,'-B',__file__,'worker',key,mode,dest],cwd=B/models[key.split('_')[0]][0],env=env,capture_output=True,text=True)
    dest.with_suffix('.log').write_text(r.stdout+'\n'+r.stderr)
    if r.returncode:
        import re
        errs=[s for s in r.stderr.splitlines() if 'Error:' in s]
        error=re.sub(r'/Users/\S+', '<local>',(errs[-1] if errs else 'process failed')[:170])
        dest.write_text(json.dumps(dict(exit=r.returncode,error=error)))
    row=json.loads(dest.read_text())
    print(key,i,mode,row.get('error',row.get('median_ms')),flush=True)
if __name__=='__main__':
    if sys.argv[1:] and sys.argv[1]=='worker':worker(sys.argv[2],sys.argv[3],Path(sys.argv[4]))
    else:
        verify()
        root.mkdir(exist_ok=True)
        cases={():list(models),('extra',):['rvm_eager','retina_cpu']}[tuple(sys.argv[1:])]
        for i in range(5):
            for j,key in enumerate(cases):
                offset=(i*2+j)%5
                for mode in modes[offset:]+modes[:offset]:launch(key,mode,i)
        verify()
