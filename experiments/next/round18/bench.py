"""Separate portable controls from the official CUDA/Triton models."""
from run import *
from contextlib import nullcontext
import statistics
base=OUT/'bench'
modes=['native','kernel-source','TorchDevice','dynamic','mpsify','kernel-dynamic','source']

def fixture(k,official,dtype):
    import torch,numpy as np
    if k=='voice':
        from bigvgan import BigVGAN
        from env import AttrDict
        net=BigVGAN(AttrDict(json.loads((B/'voice/config.json').read_text())),use_cuda_kernel=official)
        net.load_state_dict(torch.load(B/'voice/bigvgan_generator.pt',map_location='cpu',weights_only=True)['generator'],strict=True)
        net.eval()
        net.remove_weight_norm()
        return net,torch.from_numpy(np.load(B/'mels/speech0.npy',allow_pickle=False))[None],lambda m,x:m(x)
    from transformers import AutoTokenizer
    inp=AutoTokenizer.from_pretrained('EleutherAI/gpt-neox-20b',local_files_only=True)(prompt,return_tensors='pt').input_ids
    if official:
        from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
        from mamba_ssm.utils.generation import InferenceParams
        net=MambaLMHeadModel.from_pretrained(hf[k],device='cpu',dtype=dtype).eval()
    else:
        from transformers import MambaConfig, MambaForCausalLM
        conf=json.loads((B/hf[k]/'config.json').read_text())
        weights=torch.load(B/hf[k]/'pytorch_model.bin',map_location='cpu',weights_only=True,mmap=True)
        cfg=MambaConfig(vocab_size=weights['lm_head.weight'].size(0),hidden_size=conf['d_model'],
                        num_hidden_layers=conf['n_layer'],residual_in_fp32=True,layer_norm_epsilon=1e-5)
        with torch.device('meta'):net=MambaForCausalLM(cfg)
        net.load_state_dict(weights,strict=True,assign=True)
        net.to(dtype=dtype).eval()
    def generate(m,x):
        cache=InferenceParams(max_seqlen=x.size(1)+8,max_batch_size=1) if official else None
        scores=[]
        pos=x.size(1)
        for step in range(8):
            if official:
                logits=m(x,inference_params=cache,num_last_tokens=1).logits[:,-1]
                cache.seqlen_offset+=x.size(1)
            else:
                idx=None if not step else torch.full((1,),pos+step-1,dtype=torch.long,device=x.device)
                y=m(input_ids=x,use_cache=True,cache_params=cache,cache_position=idx)
                cache=y.cache_params
                logits=y.logits[:,-1]
            x=logits.argmax(-1,keepdim=True)
            scores.append(logits)
        return torch.cat(scores,dim=0)
    return net,inp,generate

def worker(k,mode,path):
    start=time.perf_counter()
    import torch,numpy as np
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    cpu=mode=='cpu'
    official=mode.startswith('kernel-')
    sync=(lambda:None) if cpu else torch.mps.synchronize
    sync()
    dtype=torch.float32 if k=='voice' or cpu else torch.float16
    target='cpu' if cpu else 'mps'
    placement=mode.removeprefix('kernel-')
    ctx=nullcontext()
    if placement in ('source','dynamic'):
        import metalport
        from metalport.placement import place
        ctx=metalport.enable('mps',root=project(k),placement=placement)
    def move(x):
        if cpu:return x
        if mode=='native':return x.to('mps')
        if placement=='source':return place(x.cuda)
        return x.cuda()
    if not official:net,x,forward=fixture(k,False,dtype)
    if mode in others:
        lib=__import__(mode)
        assert Path(lib.__file__).resolve().is_relative_to(ROOT/'.cache/compare'/mode)
    with ctx as runtime:
        if official:net,x,forward=fixture(k,True,dtype)
        net,x=move(net),move(x)
        assert x.device.type==target
        precision=collections.Counter()
        for name,w in net.named_parameters():
            want=torch.float32 if official and name.endswith(('.A_log','.D')) else dtype
            assert w.device.type==target and w.dtype==want,(name,w.device,w.dtype,want)
            precision[str(w.dtype)]+=w.numel()
        sync()
        setup=time.perf_counter()-start
        seen=collections.Counter()
        def hook(m,inp,y):
            if isinstance(m,(torch.nn.Conv1d,torch.nn.ConvTranspose1d,torch.nn.Linear)):
                for v in (m.weight,inp[0],y):assert v.device.type==target and v.dtype==dtype,(v.device,v.dtype)
                seen[type(m).__name__]+=1
        h=torch.nn.modules.module.register_module_forward_hook(hook)
        first=forward(net,x)
        sync()
        h.remove()
        assert seen and first.device.type==target
        expected=first.float().cpu().numpy()
        assert np.isfinite(expected).all() and expected.std()>0
        samples=[]
        if not cpu:
            forward(net,x)
            sync()
            for _ in range(3):
                sync()
                s=time.perf_counter()
                y=forward(net,x)
                sync()
                samples.append(1000*(time.perf_counter()-s))
            assert np.array_equal(y.float().cpu().numpy(),expected)
        assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
        np.save(path.with_suffix('.npy'),expected,allow_pickle=False)
        row=dict(samples_ms=samples,median_ms=statistics.median(samples) if samples else None,setup_s=setup,
                 rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,placement=seen,
                 input_sha256=hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest(),shape=list(x.shape),
                 output_sha256=sha(path.with_suffix('.npy')),device=target,dtype=str(dtype),fallback='0',
                 precision=precision,routes=dict(runtime.counts) if runtime else {})
        path.write_text(json.dumps(row,indent=2,allow_nan=False))

def launch(k,mode,i):
    p=base/f'{k}-{i}-{mode}.json'
    if p.exists():return
    where=env(k,mode.split('-')[-1],'bench')
    if k!='voice' and not mode.startswith('kernel-'):
        where['PYTHONPATH']=os.pathsep.join(x for x in where['PYTHONPATH'].split(os.pathsep) if x!=str(project(k)))
    r=subprocess.run([sys.executable,'-B',__file__,'worker',k,mode,p],cwd=B,env=where,text=True,capture_output=True)
    p.with_suffix('.log').write_text(r.stdout+'\n'+r.stderr)
    if r.returncode:
        errs=[s for s in r.stderr.splitlines() if 'Error:' in s]
        p.write_text(json.dumps(dict(exit=r.returncode,error=(errs or ['worker failed'])[-1][:200])))
    d=json.loads(p.read_text())
    print(k,i,mode,d.get('error',d.get('median_ms')),d.get('output_sha256','')[:7],flush=True)

def order():
    for i in range(3):
        for j,k in enumerate(cases):
            start=(i*3+j)%len(modes)
            for mode in modes[start:]+modes[:start]:yield k,mode,i

if __name__=='__main__':
    if sys.argv[1]=='worker':worker(sys.argv[2],sys.argv[3],Path(sys.argv[4]))
    else:
        base.mkdir(exist_ok=True)
        verify()
        if sys.argv[1]=='cpu':
            for k in cases:launch(k,'cpu',0)
        else:
            for k,m,i in order():launch(k,m,i)
        verify()
