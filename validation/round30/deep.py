"""Real layer-3 router and reduced synthetic DeepSeek-V3 transformer. Never load the full checkpoint."""
from pathlib import Path
import sys
import json
import hashlib
import os
import tarfile
from time import perf_counter
from statistics import median
import torch
import metalport

ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'.cache/round21/DeepSeek-V3-9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference'
B=ROOT/'.cache/round30'
OUT=ROOT/'outputs/round30'
REV='e815299b0bcbac849fa540c768ef21845365c9eb'
LOCK={'index.json':'a2c5d238ab1e8301a117336e9797e0d3551cb8f6dc9dc787318b23d8f54c9248',
      'header.bin':'482aa57df49be87b7e4569b2b23eedcd7c7202ee8e60e9ebc3ecc55441af5c05',
      'gate.bin':'df8bf74bc2fb033797ecda785ea03616951e2b8774bf60fc33baa88673aa8cbd'}


def weights():
    for k,v in LOCK.items():
        assert hashlib.sha256((B/k).read_bytes()).hexdigest()==v
    arc=SRC.parents[1]/'DeepSeek-V3.tgz'
    assert hashlib.sha256(arc.read_bytes()).hexdigest()==json.loads((ROOT/'validation/round21/lock.json').read_bytes())[arc.name]
    with tarfile.open(arc) as t:
        for k in ('kernel.py','model.py','configs/config_671B.json'):
            assert t.extractfile(str((SRC/k).relative_to(arc.parent))).read()==(SRC/k).read_bytes()
    b=(B/'header.bin').read_bytes()
    end=8+int.from_bytes(b[:8],'little')
    header=json.loads(b[8:end])
    idx=json.loads((B/'index.json').read_bytes())['weight_map']
    data=bytearray((B/'gate.bin').read_bytes())
    result={}
    for name,source,dtype,shape in [('weight','weight',torch.bfloat16,(256,7168)),
                                    ('bias','e_score_correction_bias',torch.float32,(256,))]:
        k='model.layers.3.mlp.gate.'+source
        assert idx[k]=='model-00001-of-000163.safetensors'
        meta=header[k]
        assert meta['shape']==list(shape) and meta['dtype']==('BF16' if name=='weight' else 'F32')
        a,b=[i+end-3791474383 for i in meta['data_offsets']]
        assert 0<=a<b<=len(data)
        result[name]=torch.frombuffer(data[a:b],dtype=dtype).reshape(shape).clone()
        assert result[name].isfinite().all()
    return result


def timed(fn,sync):
    y=fn()
    ms=[]
    for _ in range(5):
        sync()
        start=perf_counter()
        z=fn()
        sync()
        ms.append(1000*(perf_counter()-start))
        torch.testing.assert_close(y,z,rtol=0,atol=0)
    return y,dict(ms=ms,median_ms=median(ms))


def run(mode):
    data=weights()
    device='cpu' if mode=='cpu' else 'mps'
    sync=torch.mps.synchronize if device=='mps' else lambda:None
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    sys.path.insert(0,str(SRC))
    report=dict(stable=os.environ.get('METALPORT_STABLE_TOPK')=='1',mode=mode,device=device,revision=REV,sha256=LOCK,fallback='0')
    arrays={}
    with metalport.enable(device,root=SRC,placement='dynamic' if mode=='dynamic' else 'source') as active:
        import model as m
        assert Path(m.__file__).resolve()==SRC/'model.py'
        config=m.ModelArgs(**json.loads((SRC/'configs/config_671B.json').read_bytes()))
        for dtype in (torch.float32,torch.bfloat16):
            torch.set_default_dtype(dtype)
            key='router_'+str(dtype).split('.')[-1]
            gate=m.Gate(config)
            gate.load_state_dict(data,strict=True)
            gate.to(device)
            x=torch.randn(64,config.dim,dtype=torch.float32,generator=torch.Generator().manual_seed(108)).to(device,dtype)
            (w,i),report[key]=timed(lambda:gate(x),sync)
            assert w.device.type==i.device.type==device and w.isfinite().all() and w.shape==i.shape==(64,8)
            assert (i>=0).all() and (i<256).all()
            arrays[key]=dict(weights=w.cpu(),indices=i.cpu())
            print(key,report[key]['median_ms'],flush=True)
        for variant in ('naive','absorb'):
            for dtype in (torch.float32,torch.bfloat16):
                torch.set_default_dtype(torch.bfloat16)
                m.attn_impl=variant
                args=m.ModelArgs(max_batch_size=2,max_seq_len=32,vocab_size=256,dim=128,inter_dim=256,
                    moe_inter_dim=64,n_layers=3,n_dense_layers=1,n_heads=4,n_routed_experts=8,
                    n_shared_experts=1,n_activated_experts=2,n_expert_groups=2,n_limited_groups=1,
                    score_func='sigmoid',q_lora_rank=32,kv_lora_rank=32,qk_nope_head_dim=16,
                    qk_rope_head_dim=16,v_head_dim=16)
                model=m.Transformer(args).eval()
                gen=torch.Generator().manual_seed(108)
                for p in model.parameters():
                    if p.ndim==1:
                        p.fill_(1.)
                    else:
                        p.copy_(torch.randn(p.shape,generator=gen,dtype=torch.float32)*.025)
                if dtype==torch.float32:
                    model.float()
                torch.set_default_dtype(dtype)
                model.to(device)
                assert all(p.device.type==device for p in model.parameters())
                key=variant+'_'+str(dtype).split('.')[-1]
                tokens=torch.randint(256,(2,11),generator=gen).to(device)
                full,report[key]=timed(lambda:model(tokens),sync)
                def state():
                    return torch.cat([v.flatten() for k,v in model.named_buffers() if k.endswith('_cache')])
                cache=state().clone()
                for k,v in model.named_buffers():
                    if k.endswith('_cache'):
                        v.zero_()
                routes=[]
                def hook(mod,inp,out):
                    assert out[1].device.type==device
                    routes.append(out[1].clone())
                handles=[g.register_forward_hook(hook) for g in model.modules() if isinstance(g,m.Gate)]
                cached=[model(tokens[:,:5])]
                for j in range(5,11):
                    cached.append(model(tokens[:,j:j+1],j))
                for h in handles:
                    h.remove()
                assert len(routes)==14
                arrays[key]=dict(full=full.cpu(),prefill_cache=cache.cpu(),incremental=torch.stack(cached).cpu(),
                                 cache=state().cpu(),routes=torch.cat(routes).cpu())
                assert full.device.type==cache.device.type==device and all(t.isfinite().all() for t in arrays[key].values())
                print(key,report[key]['median_ms'],flush=True)
        report['calls']=dict(active.counts)
    dest=OUT/'stable' if report['stable'] else OUT
    dest.mkdir(exist_ok=True,parents=True)
    torch.save(arrays,dest/(mode+'.pt'))
    (dest/(mode+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(sys.argv[1])
