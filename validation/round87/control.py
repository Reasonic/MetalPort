"""Fresh-process baselines with the same weights, placement requests and inputs."""
from measure import *


@torch.inference_mode()
def control(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0' and diffusers.__version__=='0.37.1'
    reference=json.loads((OUT/'source.json').read_bytes())
    gen=torch.Generator().manual_seed(87)
    fixtures=[]
    for case in reference['cases']:
        frames,height,width=case['grid']
        tokens=case['text_tokens']
        def rand(*size):
            return torch.randn(size,generator=gen,device='cpu').half()
        seq=frames*height*width
        items=(rand(1,seq,2048),rand(1,tokens,2048),rand(1,2048),torch.arange(tokens,device='cpu')[None,:]<tokens-2)
        rope=Rope(1,1,[16,56,56])(torch.empty(1,1,frames,height,width,device='cpu'))
        inputs=tuple(v.to('mps') for v in items)
        freq=tuple(v.to('mps') for v in rope)
        fixtures.append((case,inputs,freq))
    if mode!='native':
        from validation.round41.segment import competitor
        competitor(mode)
    import backend
    torch.set_num_threads(4)
    sync=torch.mps.synchronize
    manifest=json.loads((OUT/'manifest.json').read_bytes())
    weights={}
    samples=[]
    for key,shape,kind,weight in tensors(manifest):
        if kind==1:
            result=weight.to('mps')
        else:
            w=GGUFParameter(weight.as_tensor().to('mps'),quant_type=weight.quant_type)
            times=[]
            for k in range(6):
                sync()
                t=perf_counter()
                result=backend.materialize(w)
                sync()
                times.append(1000*(perf_counter()-t))
            samples.append(dict(key=key,first_ms=times[0],warm_ms=times[1:]))
        assert result.is_mps and digest(result)==next(x['sha256'] for x in reference['gguf_files'] if x['key']==key)
        names=targets(key)
        weights.update(zip(names,result.chunk(len(names))))
    layer=model(weights)
    cases=[]
    for case,inputs,freq in fixtures:
        times=[]
        for k in range(8):
            sync()
            t=perf_counter()
            if mode=='native':
                output=layer(*inputs[:3],attention_mask=inputs[3],freqs_cis=freq)
            else:
                output=backend.forward(layer,*inputs,freq)
            sync()
            times.append(1000*(perf_counter()-t))
            assert all(v.is_mps for v in output)
            assert [digest(v) for v in output]==case['sha256']
        cases.append(dict(grid=case['grid'],sha256=case['sha256'],first_ms=times[0],warm_ms=times[1:]))
    return dict(mode=mode,device='mps',fallback=os.environ['PYTORCH_ENABLE_MPS_FALLBACK'],
                matrices=samples,cases=cases)


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/(mode+'.json')).write_text(json.dumps(control(mode),indent=2,allow_nan=False)+'\n')
