"""Time identical networks after loading. This diagnostic bypasses CLI-only failures."""
from run import B, ROOT, OUT, Path, sys, time, json, resource, os, competitors, env, subprocess, lock
import contextlib, hashlib, statistics
modes=['native','source','TorchDevice','dynamic','mpsify']
models=['yolo','swin','sam']
dest=OUT/'resident'

def fixture(k):
    import torch,cv2,numpy as np
    from types import SimpleNamespace
    image=cv2.imread(str(B/'yolo/assets/dog.jpg'))
    if k=='yolo':
        from yolox.data.data_augment import ValTransform
        from yolox.exp import get_exp
        net=get_exp(str(B/'yolo/exps/default/yolox_s.py')).get_model().eval()
        net.load_state_dict(torch.load(B/'yolo.pth',map_location='cpu',weights_only=True)['model'])
        net.head.decode_in_inference=False
        x=ValTransform()(image,None,(640,640))[0]
        return net,torch.from_numpy(x).float().unsqueeze(0)
    if k=='swin':
        from main_test_swinir import define_model
        net=define_model(SimpleNamespace(task='lightweight_sr',model_path=B/'swin.pth',scale=2)).eval()
        a=cv2.imread(str(B/'swin/testsets/Set5/LR_bicubic/X2/butterflyx2.png')).astype(np.float32)/255.
        x=torch.from_numpy(a[:,:,[2,1,0]]).permute(2,0,1)[None]
        h,w=x.shape[-2:]
        x=torch.cat([x,x.flip(2)],2)[:,:,:h+8-h%8]
        return net,torch.cat([x,x.flip(3)],3)[:,:,:,:w+8-w%8]
    from segment_anything import sam_model_registry
    from segment_anything.utils.transforms import ResizeLongestSide
    net=sam_model_registry['vit_b'](checkpoint=str(B/'sam.pth')).eval()
    a=ResizeLongestSide(1024).apply_image(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
    return net.image_encoder,net.preprocess(torch.from_numpy(a).permute(2,0,1).contiguous()[None])

def worker(k,mode,path):
    start=time.perf_counter()
    import torch,numpy as np
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    sync=torch.mps.synchronize
    sync()
    model,x=fixture(k)
    assert x.device.type=='cpu' and all(p.device.type=='cpu' for p in model.parameters())
    ctx=contextlib.nullcontext()
    if mode in competitors:
        lib=__import__(mode)
        assert Path(lib.__file__).resolve().is_relative_to(ROOT/'.cache/compare'/mode)
    elif mode!='native':
        import metalport
        from metalport.placement import place
        ctx=metalport.enable('mps',root=B/k,placement=mode)
    def move(t):
        if mode=='native':return t.to('mps')
        if mode=='source':return place(t.cuda)
        return t.cuda()
    def check(t):assert t.device.type=='mps' and t.dtype==torch.float32
    def digest(t):
        check(t)
        a=t.detach().cpu().numpy()
        assert np.isfinite(a).all() and a.std()>0
        return hashlib.sha256(a.tobytes()).hexdigest()
    with ctx:
        model,x=move(model),move(x)
        check(x)
        for w in model.parameters():check(w)
        sync()
        setup=time.perf_counter()-start
        seen=[]
        def observe(m,inputs,y):
            if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear)):
                check(m.weight);check(inputs[0]);check(y);seen.append(type(m).__name__)
        h=torch.nn.modules.module.register_module_forward_hook(observe)
        y=model(x)
        sync()
        h.remove()
        assert seen
        first=digest(y)
        for _ in range(2):
            y=model(x)
            sync()
        samples=[]
        for _ in range(5):
            sync()
            start=time.perf_counter()
            y=model(x)
            sync()
            samples.append(1000*(time.perf_counter()-start))
        assert first==digest(y) and os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
        d=dict(input_sha256=digest(x),output_sha256=first,input_shape=list(x.shape),output_shape=list(y.shape),
               dtype=str(x.dtype),layers=len(seen),setup_s=setup,median_ms=statistics.median(samples),samples_ms=samples,
               torch=torch.__version__,fallback='0',rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    path.write_text(json.dumps(d,indent=2,allow_nan=False))

def schedule():
    for i in range(3):
        for j,k in enumerate(models):
            start=(i*2+j)%len(modes)
            for mode in modes[start:]+modes[:start]:
                yield i,k,mode
if __name__=='__main__':
    if sys.argv[1:]:
        worker(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
    else:
        lock()
        dest.mkdir(exist_ok=True)
        for i,k,mode in schedule():
            path=dest/f'{k}-{i}-{mode}.json'
            if path.exists():continue
            r=subprocess.run([sys.executable,'-B',__file__,k,mode,path],env=env(k,mode),cwd=B/k,capture_output=True,text=True)
            path.with_suffix('.log').write_text(r.stdout+'\n'+r.stderr)
            if r.returncode:
                err=[s for s in r.stderr.splitlines() if 'Error:' in s]
                path.write_text(json.dumps({'error':(err or ['process failed'])[-1][:230],'exit':r.returncode}))
            d=json.loads(path.read_text())
            print(i,k,mode,d.get('error',d.get('median_ms')),flush=True)
        lock()
