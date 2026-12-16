"""Matched resident controls for nanoGPT, RAFT-Stereo and Restormer."""
import sys,time,subprocess,os,resource,json,statistics
from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace
root=Path(__file__).resolve().parents[3]
assets=root/'.cache/next'
out=root/'outputs/next/resident'
names=['native','dynamic','mpsify','source','TorchDevice']

def worker(kind,mode,path):
    start=time.perf_counter()
    import torch,numpy as np
    from PIL import Image
    sync=torch.mps.synchronize
    assert torch.backends.mps.is_available() and os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    sync()
    loc={'raft':assets/'raft','nano':root/'.cache/compat-real/nano','rest':assets/'rest'}[kind]
    sys.path.insert(0,str(loc))
    if mode in ['TorchDevice','mpsify']:
        __import__(mode)
    ctx=nullcontext()
    if mode in ('dynamic','source'):
        import metalport
        from metalport.placement import place
        ctx=metalport.enable('mps',root=loc,placement=mode)
    def move(x):
        if mode=='native':return x.to('mps')
        if mode=='source':return place(x.cuda)
        return x.cuda()
    def tensor(arr):
        return move(torch.from_numpy(arr))
    def load(file):
        return torch.load(file,map_location='cpu',weights_only=True)
    with ctx,torch.inference_mode():
        if kind=='nano':
            from model import GPT,GPTConfig
            state=load(loc/'out/ckpt.pt')
            net=GPT(GPTConfig(**state['model_args']))
            net.load_state_dict({k.removeprefix('_orig_mod.'):v for k,v in state['model'].items()})
            x=tensor(np.random.default_rng(108).integers(0,net.config.vocab_size,(1,1),dtype=np.int64))
            inputs=[x]
            def forward():return net(x)[0]
        elif kind=='raft':
            from core.raft_stereo import RAFTStereo
            from core.utils.utils import InputPadder
            cfg=SimpleNamespace(hidden_dims=[128]*3,corr_implementation='reg',corr_levels=4,corr_radius=4,
                shared_backbone=False,n_downsample=2,context_norm='batch',slow_fast_gru=False,
                n_gru_layers=3,mixed_precision=False)
            net=RAFTStereo(cfg)
            state=load(assets/'raftstereo-middlebury.pth')
            net.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()})
            images=[tensor(np.array(Image.open(assets/f'cones/im{i}.png'))).permute(2,0,1).float()[None] for i in (2,6)]
            padder=InputPadder(images[0].shape,divis_by=32)
            inputs=padder.pad(*images)
            def forward():return net(*inputs,iters=32,test_mode=True)[1]
        else:
            import yaml
            from basicsr.models.archs.restormer_arch import Restormer
            cfg=yaml.safe_load((loc/'Motion_Deblurring/Options/Deblurring_Restormer.yml').read_text())['network_g']
            cfg.pop('type')
            net=Restormer(**cfg)
            net.load_state_dict(load(assets/'motion_deblurring.pth')['params'])
            import cv2
            a=cv2.cvtColor(cv2.imread(str(assets/'blur/test/GoPro/input/portrait.jpg')),cv2.COLOR_BGR2RGB)
            x=tensor(a.astype(np.float32)/255.).permute(2,0,1)[None]
            x=torch.nn.functional.pad(x,(0,(-x.size(3))%8,0,(-x.size(2))%8),'reflect')
            inputs=[x]
            def forward():return net(x)
        net=move(net.eval())
        assert all(t.device.type=='mps' for t in inputs)
        assert all(p.device.type=='mps' and p.dtype==torch.float32 for p in net.parameters())
        seen=[]
        def verify(m,args,y):
            assert args[0].device.type=='mps' and y.device.type=='mps' and y.dtype==torch.float32
            seen.append(type(m).__name__)
        hooks=[m.register_forward_hook(verify) for m in net.modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv2d))]
        sync()
        setup=time.perf_counter()-start
        y=forward()
        sync()
        for hook in hooks:hook.remove()
        assert seen and y.device.type=='mps'
        for _ in range(2): y=forward()
        sync()
        trials=[]
        for _ in range(15 if kind=='nano' else 5):
            t=time.perf_counter()
            y=forward()
            sync()
            trials.append((time.perf_counter()-t)*1e3)
        assert y.device.type=='mps' and y.dtype==torch.float32 and y.isfinite().all().item()
        np.save(path.with_suffix('.npy'),y.cpu().numpy(),allow_pickle=False)
        row=dict(setup_s=setup,median_ms=statistics.median(trials),warm_ms=trials,torch=torch.__version__,
            rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,checked_fp32_layers=len(seen))
        path.write_text(json.dumps(row))

if __name__=='__main__':
    if sys.argv[1]=='worker':worker(sys.argv[2],sys.argv[3],Path(sys.argv[4]))
    else:
        import numpy as np
        from demo import verify
        verify()
        out.mkdir(exist_ok=True,parents=True)
        for kind in sys.argv[1:]:
            for i,order in enumerate([names,names[::-1],names[2:]+names[:2]]):
                for mode in order:
                    path=out/f'{kind}-{i}-{mode}.json'
                    if path.exists():continue
                    env=dict(os.environ,OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',PYTORCH_ENABLE_MPS_FALLBACK='0',
                         TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',PYTHONPATH=str(assets/'deps')+os.pathsep+
                         str(root/'.cache/compare'/mode if mode in ['TorchDevice','mpsify'] else root))
                    p=subprocess.run([sys.executable,'-B',__file__,'worker',kind,mode,path],env=env,text=True,capture_output=True)
                    path.with_suffix('.log').write_text(p.stderr)
                    if p.returncode:
                        path.write_text(json.dumps(dict(failure=p.stderr.strip().splitlines()[-1][:200] if p.stderr else 'aborted')))
                    row=json.loads(path.read_text())
                    print(kind,i,mode,row.get('median_ms',row.get('failure')),flush=True)
                ref=np.load(out/f'{kind}-{i}-native.npy',allow_pickle=False)
                for mode in order:
                    path=out/f'{kind}-{i}-{mode}.json'
                    row=json.loads(path.read_text())
                    if 'failure' not in row:
                        data=np.load(path.with_suffix('.npy'),allow_pickle=False)
                        row.update(max_abs=float(np.max(np.abs(ref-data))),agrees=bool(np.allclose(ref,data,atol=1e-5,rtol=1e-5)))
                        path.write_text(json.dumps(row))
