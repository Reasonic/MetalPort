"""CPU formulas plus synchronized resident timings with setup outside the clock."""
from statistics import median
from time import perf_counter

import torch

from run import ROOT, sha


def difference(a,b):
    assert a.shape == b.shape and a.dtype == b.dtype
    a,b = a.cpu().float(),b.cpu().float()
    assert a.isfinite().all() and b.isfinite().all()
    return dict(max_abs=(a-b).abs().max().item(), relative_l2=((a-b).norm()/b.norm().clamp_min(1e-20)).item())


def timing(fn,device,sync,control=None):
    if device=='cpu':
        return {}
    ops = [fn,control] if control else [fn]
    samples = [[] for f in ops]
    for i in range(10):
        for j in (range(len(ops)) if i%2==0 else reversed(range(len(ops)))):
            sync()
            start = perf_counter()
            t = ops[j]()
            sync()
            elapsed = 1000*(perf_counter()-start)
            assert t.device.type==device
            if i>=2:
                samples[j].append(elapsed)
    return dict(ms=samples,median_ms=list(map(median,samples)))


def softmax(fn,device,sync):
    rows = []
    for dtype in (torch.float32,torch.float16):
        for m,n in [(1,1),(17,73),(83,511),(257,1024)]:
            x = torch.randn(m,n+7,dtype=dtype)[:,:n]
            # Preserve a row stride larger than the active width.
            padded = torch.nn.functional.pad(x,(0,7)).to(device)
            src = padded[:,:n]
            out = torch.empty(m,n,dtype=dtype,device=device)
            def run():
                fn[(min(11,m),)](out,src,n+7,n,m,n,BLOCK_SIZE=1<<(n-1).bit_length(),num_stages=2)
                return out
            error = difference(run(),x.softmax(-1))
            assert error['max_abs'] <= (1e-6 if dtype==torch.float32 else .001)
            rows.append(dict(shape=[m,n],dtype=str(dtype),**error,**timing(run,device,sync,lambda:src.softmax(-1))))
    return dict(trials=rows)


def gemm(fn,device,sync):
    rows = []
    for m,n,k,trans in [(1,7,17,False),(71,39,129,True),(128,192,64,False),(513,511,256,True)]:
        x = torch.randn(m,k,dtype=torch.float16)
        y = torch.randn(n,k,dtype=torch.float16).T if trans else torch.randn(k,n,dtype=torch.float16)
        a,b = x.to(device),y.to(device)
        out = torch.empty(m,n,dtype=a.dtype,device=device)
        def run():
            fn[(((m+63)//64)*((n+31)//32),)](a,b,out,m,n,k,*a.stride(),*b.stride(),*out.stride(),
                BLOCK_SIZE_M=64,BLOCK_SIZE_N=32,BLOCK_SIZE_K=32,GROUP_SIZE_M=4,ACTIVATION="")
            return out
        error = difference(run(),(x.float() @ y.float()).half())
        assert error['relative_l2']<.001
        rows.append(dict(mnk=[m,n,k],transposed=trans,**error,
                         **timing(run,device,sync,lambda:(a.float()@b.float()).half())))
    return dict(trials=rows)


def quant(kernel,model,device,sync):
    from safetensors import safe_open
    from metalport.fp8 import encode, decode
    fp8 = torch.float8_e4m3fn
    raw = torch.arange(256,dtype=torch.uint8).view(fp8)
    unpacked = decode(raw.to(device)).cpu()
    torch.testing.assert_close(unpacked,raw.float(),rtol=0,atol=0,equal_nan=True)
    numbers = torch.cat([raw.float(),torch.linspace(-470,470,100001),torch.randn(8193)])
    actual = encode(numbers.to(device)).view(torch.uint8).cpu()
    assert torch.equal(actual,numbers.to(fp8).view(torch.uint8))
    rows = []
    path = ROOT/'.cache/ports/qwen/model.safetensors'
    assert sha(path)=='fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe'
    for layer in [None,'self_attn.q_proj','mlp.gate_proj']:
        if layer is None:
            w = torch.randn(131,256)
            x = torch.randn(2,3,256)
            x[0,0] = 0
        else:
            with safe_open(path,framework='pt') as f:
                w = f.get_tensor(f'model.layers.0.{layer}.weight').float()
                x = f.get_slice('model.embed_tokens.weight')[:32,:].float()
        n,k = w.shape
        pad = torch.nn.functional.pad(w,(0,0,0,(-n)%128))
        tiles = pad.view(-1,128,k//128,128)
        scale = tiles.abs().amax((1,3)).clamp_min(1e-4)/448
        b = (tiles/scale[:,None,:,None]).reshape(-1,k)[:n].to(fp8)
        weight = b.to(device)
        weight.scale = scale.to(device)
        src = x.to(device)
        wref = b.float()*scale.repeat_interleave(128,0)[:n].repeat_interleave(128,1)
        decoded = kernel.weight_dequant(weight,weight.scale)
        assert torch.equal(decoded.cpu(),wref)
        for fmt in (None,'ue8m0'):
            blocks = x.view(-1,128)
            scales = blocks.abs().amax(1).clamp_min(1e-4)/448
            if fmt:
                scales = scales.log2().ceil().exp2()
            expected = (blocks/scales[:,None]).to(fp8).view_as(x)
            a,s = kernel.act_quant(src,128,fmt)
            assert a.dtype==fp8 and a.device.type==s.device.type==device
            assert torch.equal(a.view(torch.uint8).cpu(),expected.view(torch.uint8))
            torch.testing.assert_close(s.cpu().flatten(),scales,atol=0,rtol=1e-6)
            xref = (expected.float().view(-1,128)*scales[:,None]).view_as(x)
            ref = torch.nn.functional.linear(xref,wref)
            model.gemm_impl = 'fp8'
            def run():
                return model.linear(src,weight,None,fmt)
            result = run()
            assert result.device.type==device
            error = difference(result,ref)
            assert error['relative_l2']<1e-5
            vs_dense = difference(result,torch.nn.functional.linear(x,w))
            rows.append(dict(layer=layer,shape=list(x.shape),weight=list(w.shape),scale_fmt=fmt,
                             vs_fp8_cpu=error,vs_original_fp32=vs_dense,**timing(run,device,sync)))
        model.gemm_impl = 'bf16'
        out = model.linear(src,weight,None,None)
        assert difference(out,torch.nn.functional.linear(x,wref))['relative_l2']<1e-5
    return dict(decoded_codes=256,encoded_values=numbers.numel(),trials=rows)
