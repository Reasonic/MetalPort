"""Check exact first-shard ranges before packaging the original tensor bytes locally."""
from pathlib import Path
import sys
import json
import hashlib
import torch
from safetensors.torch import save_file

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.cache/round61'
OUT=ROOT/'outputs/round61'
sys.path.insert(1,str(ROOT/'validation/round30'))
from deep import weights, SRC, B, REV

DIGEST='19b0cbe890e936484e6de0559b7b206e2272242aeca033156df136f47ba63161'
PARTS=('shared_experts','experts.0')
FILE=BASE/'pair.safetensors'


def names(part):
    return tuple('model.layers.3.mlp.'+part+'.'+key+'_proj.weight' for key in ('gate','up','down'))


def prepare():
    weights()
    idx=json.loads((B/'index.json').read_bytes())['weight_map']
    raw=(B/'header.bin').read_bytes()
    end=8+int.from_bytes(raw[:8],'little')
    header=json.loads(raw[8:end])
    data=bytearray((BASE/'experts.bin').read_bytes())
    assert len(data)==88101888 and hashlib.sha256(data).hexdigest()==DIGEST
    result={}
    cursor=0
    for part in PARTS:
        for j,key in enumerate(names(part)):
            rows,cols=(7168,2048) if j==2 else (2048,7168)
            for name,dtype,shape,t in [(key,'F8_E4M3',[rows,cols],torch.float8_e4m3fn),
                                       (key+'_scale_inv','F32',[rows//128,cols//128],torch.float32)]:
                assert idx[name]=='model-00001-of-000163.safetensors'
                meta=header[name]
                assert meta['dtype']==dtype and meta['shape']==shape
                a,b=[x+end-3795145423 for x in meta['data_offsets']]
                assert a==cursor and a<b<=len(data)
                result[name]=torch.frombuffer(data[a:b],dtype=t).reshape(shape).clone()
                cursor=b
    assert cursor==len(data)
    save_file(result,str(FILE))
    print('verified',len(result),cursor,REV)


if __name__=='__main__':
    prepare()
