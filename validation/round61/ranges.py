"""Reproduce the complete routing path for one fixed input using only exact file ranges."""
import json
import hashlib
import struct
import subprocess

from prepare import BASE, ROOT, REV, B, names, FILE, PARTS, prepare, torch, save_file

HERE=ROOT/'validation/round61'
EXPERTS=(48,196,0,198,75,80,197,46)


def get(shard,lo,size,stem):
    expected=json.loads((HERE/'ranges.json').read_bytes())[stem]
    assert (shard,lo,size)==(expected['shard'],expected['offset'],expected['length'])
    path=BASE/(stem+'.bin')
    if not path.exists():
        assert 0<size<=44100000 and lo>=0
        url=f'https://huggingface.co/deepseek-ai/DeepSeek-V3/resolve/{REV}/{shard}?part={stem}'
        subprocess.run(['curl','--proto','=https','-fsSL','--connect-timeout','15','--max-time','90',
                        '--retry','2','--range',f'{lo}-{lo+size-1}','--max-filesize',str(size),url,
                        '-o',str(path)],check=True)
    data=path.read_bytes()
    assert len(data)==size and hashlib.sha256(data).hexdigest()==expected['sha256']
    return data,dict(shard=shard,offset=lo,length=size,sha256=hashlib.sha256(data).hexdigest())


def download():
    prepare()
    idx=json.loads((B/'index.json').read_bytes())['weight_map']
    meta={}
    headers={}
    for expert in EXPERTS:
        if expert==0:
            continue
        keys=names(f'experts.{expert}')
        shard=idx[keys[0]]
        assert shard in ('model-00002-of-000163.safetensors','model-00003-of-000163.safetensors')
        if shard not in headers:
            stem='header'+shard[6:11]
            data,meta[stem]=get(shard,0,1048576,stem)
            end=8+struct.unpack('<Q',data[:8])[0]
            assert end<=len(data)
            headers[shard]=(json.loads(data[8:end]),end)
        header,offset=headers[shard]
        lo=header[keys[0]]['data_offsets'][0]
        stem=f'expert{expert}'
        data,meta[stem]=get(shard,offset+lo,44050944,stem)
        at=0
        state={}
        for i,k in enumerate(keys):
            m,n=(7168,2048) if i==2 else (2048,7168)
            for key,shape,fmt,dtype in [(k,[m,n],'F8_E4M3',torch.float8_e4m3fn),
                                        (k+'_scale_inv',[m//128,n//128],'F32',torch.float32)]:
                v=header[key]
                assert idx[key]==shard and v['dtype']==fmt and v['shape']==shape
                a,b=[x-lo for x in v['data_offsets']]
                assert a==at and a<b<=len(data)
                state[key]=torch.frombuffer(bytearray(data[a:b]),dtype=dtype).reshape(shape).clone()
                at=b
        assert at==len(data)
        save_file(state,str(BASE/(stem+'.safetensors')))
        print(stem,meta[stem]['sha256'],flush=True)
    assert meta==json.loads((HERE/'ranges.json').read_bytes())


if __name__=='__main__':
    download()
