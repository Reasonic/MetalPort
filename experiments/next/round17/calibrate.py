"""Validate the public opt-in selector separately from the five-runtime comparison."""
from run import *
from bench import fixture
from score import write
import statistics

def worker(k,path):
    import torch,numpy as np
    import metalport
    from metalport.placement import place
    from metalport.factories import tune_factories
    torch.set_num_threads(4)
    sync=torch.mps.synchronize
    if k=='swin':
        import cv2
        from types import SimpleNamespace
        from main_test_swinir import define_model
        src=ROOT/'.cache/round16/swin'
        net=define_model(SimpleNamespace(task='lightweight_sr',model_path=src.parent/'swin.pth',scale=2)).eval()
        a=cv2.imread(str(src/'testsets/Set5/LR_bicubic/X2/butterflyx2.png')).astype(np.float32)/255.
        x=torch.from_numpy(a[:,:,[2,1,0]]).permute(2,0,1)[None]
        h,w=x.shape[-2:]
        x=torch.cat([x,x.flip(2)],2)[:,:,:h+8-h%8]
        xs=[torch.cat([x,x.flip(3)],3)[:,:,:,:w+8-w%8]]
        call=lambda n,args:n(*args)
    else:
        src=project(k)
        net,xs,call=fixture(k)
    with metalport.enable('mps',root=src,placement='source'):
        net=place(net.cuda)
        args=tuple(place(x.cuda) for x in xs)
        def predict(*x):return call(net,x)
        def digest(t):
            assert t.is_mps and t.dtype==torch.float32 and torch.isfinite(t).all()
            return hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()
        ref=digest(predict(*args))
        native=(ROOT/'evidence/round16/resident.json' if k=='swin' else E/'resident.json')
        entry=json.loads(native.read_text())['trials'][k]['native'][0]
        assert ref==entry.get('output_sha256',entry.get('output_hash'))
        sync()
        start=time.perf_counter()
        selected,report=tune_factories(predict,[args],repeats=6)
        sync()
        setup=time.perf_counter()-start
        # Same shape and layout, different content. Do not expose this case during calibration.
        held=tuple(v.flip(-2) for v in args)
        assert all(v.stride()==t.stride() and not torch.equal(v,t) for v,t in zip(args,held))
        target=digest(predict(*held))
        assert digest(selected(*held))==target and digest(selected(*args))==ref
        with torch.device('mps'):
            candidate=predict(*held)
        assert digest(candidate)==target
        assert torch.empty(1).device.type=='cpu'
        post={}
        if report['selected']=='mps':
            post={'selected':[],'default':[]}
            for i in range(6):
                for tag in (['selected','default'] if i%2 else ['default','selected']):
                    fn=selected if tag=='selected' else predict
                    sync()
                    start=time.perf_counter()
                    y=fn(*held)
                    sync()
                    post[tag].append((time.perf_counter()-start)*1000)
            assert digest(y)==target
        row=dict(calibration_s=setup,report=report,reference_sha256=ref,held_out_sha256=target,
                 held_out_matches=True,post_ms=post,shape=[list(x.shape) for x in args])
        path.write_text(json.dumps(row,indent=2,allow_nan=False))

if __name__=='__main__':
    if sys.argv[1:]:worker(sys.argv[1],Path(sys.argv[2]))
    else:
        data={}
        for k in ['swin','flow','stereo','s2']:
            path=OUT/(k+'-tuning.json')
            envs=env(k,'source')
            if k=='swin':
                envs['PYTHONPATH']=str(ROOT/'.cache/round16/swin')+os.pathsep+envs['PYTHONPATH']
            if not path.exists():
                subprocess.run([sys.executable,'-B',__file__,k,path],env=envs,check=True)
            d=data[k]=json.loads(path.read_text())
            print(k,d['report']['selected'],round(d['calibration_s'],2),[r['medians_ms'] for r in d['report']['results'].values()],
                  {mode:statistics.median(t) for mode,t in d['post_ms'].items()},flush=True)
        write('calibration.json',dict(selector_sha256=sha(ROOT/'metalport/factories.py'),trials=data))
