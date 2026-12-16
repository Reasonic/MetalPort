"""Matched resident MPS controls and an isolated factory placement experiment."""
from run import B,ROOT,OUT,E,sys,os,json,env,project,cases,competitors,subprocess,Path,time,resource,verify
import contextlib,statistics,hashlib
from types import SimpleNamespace
modes=['native','source','mpsify','dynamic','TorchDevice','scoped']
folder=OUT/'bench'

def fixture(k):
    import numpy as np, torch
    with np.load(OUT/'cpu'/k/'cpu/fixture.npz',allow_pickle=False) as f:
        xs=[torch.from_numpy(f[v]) for v in f.files]
    if k=='s2':
        from main_test_swin2sr import define_model
        net=define_model(SimpleNamespace(task='classical_sr',model_path=B/'s2.pth',scale=2,training_patch_size=64)).eval()
        return net,xs,lambda n,x:n(*x)
    from unimatch.unimatch import UniMatch
    net=UniMatch(num_scales=2,upsample_factor=4,reg_refine=True,task=k).eval()
    net.load_state_dict(torch.load(B/(k+'.pth'),map_location='cpu',weights_only=True)['model'],strict=True)
    kw=dict(attn_type='swin' if k=='flow' else 'self_swin2d_cross_swin1d',attn_splits_list=[2,8],corr_radius_list=[-1,4],
            prop_radius_list=[-1,1],num_reg_refine=6 if k=='flow' else 3,task=k)
    return net,xs,lambda n,x:n(*x,**kw)['flow_preds'][-1]

def worker(k,mode,dest):
    start=time.perf_counter()
    import torch,numpy as np
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    sync=torch.mps.synchronize
    sync()
    net,xs,call=fixture(k)
    assert all(t.device.type=='cpu' for t in xs+list(net.parameters()))
    ctx=contextlib.nullcontext()
    if mode in competitors:
        module=__import__(mode)
        assert Path(module.__file__).resolve().is_relative_to(ROOT/'.cache/compare'/mode)
    elif mode!='native':
        import metalport
        from metalport.placement import place
        ctx=metalport.enable('mps',root=project(k),placement='dynamic' if mode=='dynamic' else 'source')
    def move(t):
        if mode=='native':return t.to('mps')
        if mode in ('source','scoped'):return place(t.cuda)
        return t.cuda()
    def check(t):assert t.device.type=='mps' and t.dtype==torch.float32,(t.device,t.dtype)
    def digest(t):
        check(t)
        a=t.detach().cpu().numpy()
        assert np.isfinite(a).all() and a.std()>0
        return hashlib.sha256(a.tobytes()).hexdigest()
    with ctx:
        net=move(net)
        xs=[move(v) for v in xs]
        for v in xs+list(net.parameters()):check(v)
        sync()
        setup=time.perf_counter()-start
        seen=[]
        def observe(m,inp,y):
            if isinstance(m,(torch.nn.Linear,torch.nn.Conv2d)):
                check(m.weight);check(inp[0]);check(y);seen.append(type(m).__name__)
        h=torch.nn.modules.module.register_module_forward_hook(observe)
        def forward():
            if mode=='scoped':
                with torch.device('mps'):return call(net,xs)
            return call(net,xs)
        first=digest(forward())
        h.remove()
        assert seen
        for _ in range(2):
            y=forward()
            sync()
        ts=[]
        for _ in range(5):
            sync()
            start=time.perf_counter()
            y=forward()
            sync()
            ts.append(1000*(time.perf_counter()-start))
        assert first==digest(y) and os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
        rec=dict(shape=[list(x.shape) for x in xs],input_hashes=[digest(x) for x in xs],output_hash=first,output_shape=list(y.shape),
                 layers=len(seen),dtype=str(y.dtype),fallback='0',samples_ms=ts,median_ms=statistics.median(ts),setup_s=setup,
                 rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        dest.write_text(json.dumps(rec,indent=2,allow_nan=False))
def order():
    for i in range(3):
        for j,k in enumerate(cases):
            start=(i*2+j)%len(modes)
            for mode in modes[start:]+modes[:start]:yield i,k,mode

if __name__=='__main__':
    if sys.argv[1:]:worker(*sys.argv[1:3],Path(sys.argv[3]))
    else:
        verify()
        folder.mkdir(exist_ok=True)
        for i,k,mode in order():
            path=folder/f'{k}-{i}-{mode}.json'
            if path.exists():continue
            r=subprocess.run([sys.executable,'-B',__file__,k,mode,path],cwd=project(k),env=env(k,mode),capture_output=True,text=True)
            path.with_suffix('.log').write_text(r.stdout+'\n'+r.stderr)
            if r.returncode:
                errs=[s for s in r.stderr.splitlines() if 'Error:' in s]
                path.write_text(json.dumps(dict(exit=r.returncode,error=(errs or ['failure'])[-1][:200])))
            row=json.loads(path.read_text())
            print(k,i,mode,row.get('error',row.get('median_ms')),row.get('output_hash','')[:7],flush=True)
        verify()
