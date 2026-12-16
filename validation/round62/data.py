"""Bounded, verified reads for a full-width layer 3 checkpoint test."""
import hashlib
import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=ROOT/'.cache/round62'
OUT=ROOT/'outputs/round62'
sys.path.insert(1,str(ROOT/'validation/round61'))
from prepare import SRC, REV, weights, B, BASE as OLD, names, DIGEST

ATTN={'wq_a':'q_a_proj','q_norm':'q_a_layernorm','wq_b':'q_b_proj',
      'wkv_a':'kv_a_proj_with_mqa','kv_norm':'kv_a_layernorm',
      'wkv_b':'kv_b_proj','wo':'o_proj'}
HASH={'attn':'d8cd2319e7873c504ce9197458220b23c20fa6e1d8ee825179375e67bbc2b1de',
      'norm':'3df47a23119aa2bde2ef10044dff73a8f454590a7f0c19a4afd84808fea5b8e2',
      'header4':'87afa75a93dc3951418949614e4ac66447952124c2d1789521919d7f3ad244f1'}
DT={'BF16':torch.bfloat16,'F32':torch.float32,'F8_E4M3':torch.float8_e4m3fn}


def checked(p,digest):
    data=p.read_bytes()
    assert hashlib.sha256(data).hexdigest()==digest
    return data


def headers():
    weights()
    idx=json.loads((B/'index.json').read_bytes())['weight_map']
    lock=json.loads((HERE.parent/'round61/ranges.json').read_bytes())
    heads=[(B/'header.bin').read_bytes()]
    for i in (2,3):
        name=f'header{i:05}'
        heads.append(checked(OLD/(name+'.bin'),lock[name]['sha256']))
    heads.append(checked(BASE/'header4.bin',HASH['header4']))
    result={}
    for i,data in enumerate(heads,1):
        end=8+int.from_bytes(data[:8],'little')
        assert end<=len(data)
        for key,v in json.loads(data[8:end]).items():
            if not key.startswith('model.layers.3.'):
                continue
            assert idx[key]==f'model-{i:05}-of-000163.safetensors'
            a,b=v['data_offsets']
            result[key]=(idx[key],a+end,b+end,DT[v['dtype']],v['shape'])
    return result


def extract(head,data,offset,mapping):
    raw=bytearray(data)
    at=0
    state={}
    for local,key in mapping.items():
        for suffix in ('','_scale_inv'):
            if suffix and key+suffix not in head:
                continue
            _,a,b,dtype,shape=head[key+suffix]
            assert a-offset==at and a<b<=offset+len(data)
            state[local+suffix]=torch.frombuffer(memoryview(raw)[at:b-offset],dtype=dtype).reshape(shape)
            at=b-offset
    assert at==len(data)
    return state


def attention(head):
    state=extract(head,checked(BASE/'attn.bin',HASH['attn']),3604319215,
                  {k+'.weight':'model.layers.3.self_attn.'+v+'.weight' for k,v in ATTN.items()})
    norm=extract(head,checked(BASE/'norm.bin',HASH['norm']),1277554636,
                 {'attn':'model.layers.3.input_layernorm.weight',
                  'ffn':'model.layers.3.post_attention_layernorm.weight'})
    return state,norm


def expert(head,i,lock):
    keys=names('shared_experts' if i==-1 else f'experts.{i}')
    if i in (-1,0):
        data=checked(OLD/'experts.bin',DIGEST)
        data=data[:44050944] if i==-1 else data[44050944:]
    else:
        data=checked(BASE/f'e{i}.bin',lock[str(i)]['sha256'])
    return extract(head,data,head[keys[0]][1],dict(zip(('w1.weight','w3.weight','w2.weight'),keys)))


def decode(state):
    result={}
    for key,x in state.items():
        if key.endswith('_scale_inv'):
            continue
        y=x.float()
        if x.dtype==torch.float8_e4m3fn:
            scale=state[key+'_scale_inv'].repeat_interleave(128,0).repeat_interleave(128,1)
            y*=scale[:x.size(0),:x.size(1)]
        result[key]=y
    return result


def inputs():
    return torch.randn(1,3,7168,generator=torch.Generator().manual_seed(626))


def reference(m,config,state,norm):
    # Explicit K/V expansion on the CPU, full context in one pass.
    w=decode(state)
    x=inputs()
    def rms(y,weight):
        return y*(y.square().mean(-1,keepdim=True)+1e-6).rsqrt()*weight.float()
    def linear(y,key):
        return F.linear(y,w[key+'.weight'])
    def rotate(y):
        a,b=y[...,::2],y[...,1::2]
        c,s=freq.real,freq.imag
        return torch.stack((a*c-b*s,a*s+b*c),dim=-1).flatten(-2)
    freq=m.precompute_freqs_cis(config)[:3].view(1,3,1,32)
    h=rms(x,norm['attn'])
    q=linear(rms(linear(h,'wq_a'),w['q_norm.weight']),'wq_b').view(1,3,128,192)
    q=torch.cat((q[...,:128],rotate(q[...,128:])),dim=-1)
    kv=linear(h,'wkv_a')
    latent=rms(kv[...,:512],w['kv_norm.weight'])
    pe=rotate(kv[...,512:].unsqueeze(2))
    k,v=linear(latent,'wkv_b').view(1,3,128,256).chunk(2,dim=-1)
    k=torch.cat((k,pe.expand(-1,-1,128,-1)),dim=-1)
    import math
    scale=192**-.5*(1+.1*config.mscale*math.log(config.rope_factor))**2
    out=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),
                                      is_causal=True,scale=scale)
    attn=linear(out.transpose(1,2).flatten(2),'wo')
    residual=x+attn
    z=rms(residual,norm['ffn']).view(3,-1)
    data=weights()
    scores=F.linear(z,data['weight'].float()).sigmoid()
    ranked=scores+data['bias']
    groups=ranked.view(3,8,32).topk(2,dim=2).values.sum(-1).topk(4).indices
    keep=torch.zeros(3,8,dtype=torch.bool).scatter_(1,groups,True).repeat_interleave(32,1)
    ids=ranked.masked_fill(~keep,-torch.inf).topk(8).indices
    coeff=scores.gather(1,ids)
    coeff=coeff/coeff.sum(-1,keepdim=True)*2.5
    return dict(ids=ids,coeff=coeff,z=z,residual=residual,attn=attn,kv_cache=latent,
                pe_cache=pe.squeeze(2),k_cache=k,v_cache=v)


def upstream():
    sys.path.insert(0,str(SRC))
    import model as m
    assert Path(m.__file__).resolve()==SRC/'model.py' and m.world_size==1
    config=m.ModelArgs(**json.loads((SRC/'configs/config_671B.json').read_bytes()))
    config.max_batch_size=1
    return m,config
