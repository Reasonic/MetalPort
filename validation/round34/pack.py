"""Prepare derived checkpoints on CPU without mutating the pretrained model."""
import hashlib
import json
import torch
from safetensors.torch import save_file
from reference import B,ROOT,reference

NANO=ROOT/'.cache/compat-real/nano'
LOCK={'model.py':'7c01703240dbec5d554527dc666e35b3df8391d0b117fddc07afcf325a21d11c',
      'out/ckpt.pt':'068258998046d93dfaf5cd816d00d28c98e59e739bc072c071618889bf4a2e23'}


def checkpoint():
    for k,v in LOCK.items():
        assert hashlib.sha256((NANO/k).read_bytes()).hexdigest()==v
    path=NANO/'out/ckpt.pt'
    assert not torch.serialization.get_unsafe_globals_in_checkpoint(path)
    return torch.load(path,weights_only=True,map_location='cpu')


def pack():
    e=reference()
    model=checkpoint()['model']
    weights={k:t for k,t in model.items() if t.ndim==2 and k.startswith('transformer.h.')}
    assert len(weights)==24
    for fmt in ('nf4','fp4','int8'):
        bank={}
        for k,t in weights.items():
            if fmt=='int8':
                bank[k],bank[k[:-6]+'SCB'],_=e['int8_vectorwise_quant'](t)
                continue
            packed,absmax=e['quantize_4bit'](t,64,fmt,torch.uint8)
            code=e['get_4bit_type'](fmt,device='cpu')
            meta=dict(blocksize=64,shape=list(t.shape),dtype='float32',quant_type=fmt)
            if fmt=='nf4':
                offset=absmax.mean()
                nested=e['create_dynamic_map']()
                absmax,scales=e['quantize_blockwise'](absmax-offset,nested,256)
                meta.update(nested_offset=offset.item(),nested_dtype='float32',nested_blocksize=256)
                bank[k+'.nested_quant_map']=nested
                bank[k+'.nested_absmax']=scales
            bank[k]=packed
            bank[k+'.absmax']=absmax
            bank[k+'.quant_map']=code.clone()
            bank[k+'.quant_state.bitsandbytes__'+fmt]=torch.tensor(list(json.dumps(meta).encode()),dtype=torch.uint8)
        save_file(bank,B/(fmt+'.safetensors'))
        print(fmt,len(bank),flush=True)


if __name__=='__main__':
    pack()
