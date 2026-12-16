"""Compare pinned parameter shapes without loading checkpoint values."""
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import struct

ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'.cache/round83'
OUT=ROOT/'evidence/round83'


def header(b):
    f=io.BytesIO(b)
    def number(code):
        return struct.unpack('<'+code,f.read(struct.calcsize('<'+code)))[0]
    def string():
        n=number('Q')
        if n>4096:
            raise ValueError('Invalid metadata string')
        return f.read(n).decode()
    if f.read(4)!=b'GGUF' or number('I')!=3:
        raise ValueError('Expected GGUF v3')
    count,fields=number('Q'),number('Q')
    if count>100000 or fields>1024:
        raise ValueError('Oversized header')
    for _ in range(fields):
        string()
        kind=number('I')
        if kind==8:
            string()
        elif kind==4:
            number('I')
        else:
            raise ValueError('Only string and uint32 metadata in this fixture')
    info={}
    for _ in range(count):
        name=string()
        n=number('I')
        if name in info or not 1<=n<=5:
            raise ValueError('Invalid tensor metadata')
        shape=tuple(number('Q') for _ in range(n))[::-1]
        if not all(shape):
            raise ValueError('Invalid shape')
        info[name]=(shape,number('I'),number('Q'))
    return info,f.tell()


def expanded(info):
    counts=Counter()
    splits=0
    for name,(shape,kind,offset) in info.items():
        if name.endswith(('qkv.weight','qkv.bias')):
            if shape[0]%3:
                raise ValueError('Not an equal-width QKV group')
            counts[(shape[0]//3,*shape[1:])]+=3
            splits+=1
        else:
            counts[shape]+=1
    return counts,splits


def main():
    full=json.loads((SRC/'full.json').read_bytes())
    gg=json.loads((SRC/'gguf.json').read_bytes())
    assert gg['sha']=='6aac325460d2f2cfe49ad8fb71f5ed2e4f1c5e24'
    assert full['sha']=='286be7ce72277246578a3e3cc2487e95ddae5bcf'
    part=next(x for x in gg['siblings'] if x['rfilename']=='480p/hunyuanvideo1.5_480p_t2v-Q4_K_M.gguf')
    raw=(SRC/'header.bin').read_bytes()
    info,size=header(raw)
    for bad in (raw[:size-1],b'bad!'+raw[4:]):
        try:
            header(bad)
        except (ValueError,struct.error):
            pass
        else:
            raise AssertionError('Bad GGUF metadata accepted')
    try:
        expanded({'attention.qkv.weight':((10,1),0,0)})
    except ValueError:
        pass
    else:
        raise AssertionError('Uneven QKV accepted')
    counts,splits=expanded(info)
    index=json.loads((SRC/'index.json').read_bytes())['weight_map']
    tensors={}
    hashes={}
    for name in sorted(set(index.values())):
        b=(SRC/(name+'.head')).read_bytes()
        n=int.from_bytes(b[:8],'little')
        assert 0<n<=len(b)-8
        hashes[name]=sha256(b[:8+n]).hexdigest()
        for key,item in json.loads(b[8:8+n]).items():
            if key!='__metadata__':
                assert key not in tensors and index[key]==name
                tensors[key]=tuple(item['shape'])
    assert len(info)==1361 and splits==220 and len(tensors)==len(index)==1801
    assert Counter(tensors.values())==counts
    components=Counter()
    for x in full['siblings']:
        if x['rfilename'].endswith('.safetensors'):
            components[x['rfilename'].split('/')[0]]+=x['size']
    result=dict(full_revision=full['sha'],gguf_revision=gg['sha'],gguf_bytes=part['size'],
                gguf_header_sha256=sha256(raw[:size]).hexdigest(),component_bytes=components,
                alternate_weight_bytes=sum(components.values())-components['transformer']+part['size'],
                safetensors_header_sha256=hashes,packed_tensors=len(info),qkv_splits=splits,
                reference_tensors=len(tensors),shape_counts_equal=True,weight_values_verified=False)
    previous=json.loads((ROOT/'evidence/round82/results.json').read_bytes())
    runtime={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'metalport').iterdir())
             if p.suffix in ('.py','.metal','.cu')}
    assert runtime==previous['runtime']
    result.update(runtime=runtime,suite_reused='round81',tests=previous['tests'],wheel_tests=previous['wheel_tests'])
    print(result['alternate_weight_bytes'],components)
    (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
