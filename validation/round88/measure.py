"""Exercise the upstream HunyuanVideo 1.5 transformer with bounded weight residency."""
import json
import os
import sys
import hashlib
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from statistics import median
import torch
import numpy as np
import gguf
import diffusers
from diffusers.models.transformers.transformer_hunyuan_video15 import HunyuanVideo15Transformer3DModel
from diffusers.quantizers.gguf.utils import GGUFParameter
import metalport

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.append(str(ROOT/'validation/round87'))
from mapping import names
from weights import header
OUT=ROOT/'outputs/round88'
FILE=ROOT/'.cache/round88/transformer.gguf'
SHA='3b6c3a2703b07e14538993cadca08a5364822f93a303665204c055ffe254aea8'


def index(model):
    assert FILE.stat().st_size==5090407648
    with FILE.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==SHA
    with FILE.open('rb') as f:
        entries,n=header(f.read(1048576))
    base=(n+31)//32*32
    state=model.state_dict()
    groups={i:[] for i in range(-1,54)}
    found=set()
    for key,(shape,kind,offset) in entries.items():
        keys=names(key)
        block=int(key.split('.')[1]) if key.startswith('double_blocks.') else -1
        assert shape[0]%len(keys)==0
        for name in keys:
            assert name not in found and state[name].shape==(shape[0]//len(keys),*shape[1:]),name
            found.add(name)
        groups[block].append((keys,shape,kind,offset+base))
    assert found==set(state) and len(found)==1801
    return groups


def load(rows,unpack):
    state={}
    with FILE.open('rb') as f:
        for keys,shape,kind,offset in rows:
            dtype={0:np.float32,1:np.float16,12:np.uint8,13:np.uint8}[kind]
            size=int(np.prod(shape))
            if kind in (12,13):
                assert shape[-1]%256==0
                size=size//256*{12:144,13:176}[kind]
            f.seek(offset)
            buf=np.fromfile(f,dtype,count=size)
            assert len(buf)==size
            if kind in (12,13):
                data=torch.from_numpy(buf.reshape(shape[0],-1)).to('mps')
                t=unpack(GGUFParameter(data,quant_type=gguf.GGMLQuantizationType(kind)))
            else:
                t=torch.from_numpy(buf.reshape(shape)).half().to('mps')
            assert tuple(t.shape)==shape and t.is_mps and t.dtype==torch.float16
            if keys[0].startswith('norm_out.linear.'):
                t=torch.cat(t.chunk(2)[::-1])
            for key,value in zip(keys,t.chunk(len(keys))):
                state[key]=value
    return state


def fixture():
    g=torch.Generator().manual_seed(88)
    def rand(*shape):
        return torch.randn(shape,generator=g).half()
    return dict(hidden_states=torch.cat((rand(1,32,2,8,8),torch.zeros(1,33,2,8,8).half()),dim=1),
                timestep=torch.tensor([850.],dtype=torch.float16),
                encoder_hidden_states=rand(1,17,3584),encoder_attention_mask=torch.arange(17)[None,:]<15,
                encoder_hidden_states_2=rand(1,11,1472),encoder_attention_mask_2=torch.arange(11)[None,:]<8,
                image_embeds=torch.zeros(1,5,1152,dtype=torch.float16))


def digest(t):
    return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0' and diffusers.__version__=='0.37.1'
    torch.set_num_threads(4)
    start=perf_counter()
    with torch.device('meta'):
        model=HunyuanVideo15Transformer3DModel(task_type='t2v').eval()
    groups=index(model)
    placeholders=[b.state_dict() for b in model.transformer_blocks]
    samples=fixture()
    hashes={k:digest(t) for k,t in samples.items()}
    inputs={k:v.to('mps') for k,v in samples.items()}
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
    stream=metalport.enable('mps',root=HERE,placement=mode) if mode in ('source','dynamic') else nullcontext()
    with stream as ctx:
        import backend
        sync=torch.mps.synchronize
        base=load(groups[-1],backend.unpack)
        result=model.load_state_dict(base,assign=True,strict=False)
        assert len(result.missing_keys)==54*32 and not result.unexpected_keys
        assert all(k.startswith('transformer_blocks.') for k in result.missing_keys)
        assert all(t.is_mps for k,t in model.named_parameters() if not k.startswith('transformer_blocks.'))
        seen=[]
        peaks=[]
        loaded=[]
        trace=[]
        def before(module,args):
            idx=len(seen)
            assert module is model.transformer_blocks[idx]
            assert all(t.is_meta for t in module.parameters())
            t=perf_counter()
            values=load(groups[idx],backend.unpack)
            prefix=f'transformer_blocks.{idx}.'
            local={k.removeprefix(prefix):v for k,v in values.items()}
            module.load_state_dict(local,strict=True,assign=True)
            assert all(v.is_mps for v in module.parameters())
            sync()
            loaded.append(perf_counter()-t)
        def after(module,args,output):
            sync()
            peaks.append((torch.mps.current_allocated_memory(),torch.mps.driver_allocated_memory()))
            assert peaks[-1][1]<8*1024**3,(len(seen),peaks[-1])
            if tracing:
                assert all(v.is_mps and torch.isfinite(v).all() for v in output),len(seen)
                trace.append([digest(v) for v in output])
            seen.append(len(seen))
            module.load_state_dict(placeholders[len(seen)-1],strict=True,assign=True)
            assert all(v.is_meta for v in module.parameters())
        for b in model.transformer_blocks:
            b.register_forward_pre_hook(before)
            b.register_forward_hook(after)
        sync()
        setup=perf_counter()-start
        rows=[]
        for i in range(4):
            tracing=i==0
            seen.clear()
            loaded.clear()
            sync()
            start=perf_counter()
            y=model(**inputs,return_dict=False)[0] if mode=='native' else backend.forward(model,inputs)
            sync()
            elapsed=perf_counter()-start
            assert seen==list(range(54)) and len(loaded)==54
            assert y.is_mps and y.dtype==torch.float16 and tuple(y.shape)==(1,32,2,8,8)
            assert torch.isfinite(y).all() and y.abs().max()>0
            row=dict(elapsed_s=elapsed,load_s=sum(loaded),sha256=digest(y))
            if rows:
                assert row['sha256']==rows[0]['sha256']
            rows.append(row)
            print(mode,i,row,flush=True)
        return dict(mode=mode,device='mps',fallback=os.environ['PYTORCH_ENABLE_MPS_FALLBACK'],checkpoint=SHA,inputs=hashes,setup_s=setup,
                    trace=trace,first=rows[0],warm=rows[1:],median_s=median(r['elapsed_s'] for r in rows[1:]),
                    max_sample_bytes=list(map(max,zip(*peaks))),calls=dict(ctx.counts) if ctx else {})


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/(mode+'.json')).write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
