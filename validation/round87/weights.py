"""Bounded public byte ranges only. Validate both the server offset and the length."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'validation/round83'))
from metadata import SRC,header

DEST=ROOT/'.cache/round87'
OUT=ROOT/'outputs/round87'
GG='https://huggingface.co/jayn7/HunyuanVideo-1.5_T2V_480p-GGUF/resolve/6aac325460d2f2cfe49ad8fb71f5ed2e4f1c5e24/480p/hunyuanvideo1.5_480p_t2v-Q4_K_M.gguf'
FULL='https://huggingface.co/hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v/resolve/286be7ce72277246578a3e3cc2487e95ddae5bcf/transformer/'


def fetch(url,file,start,length):
    assert 0<length<=90000000 and start>=0
    end=start+length-1
    request=f'{start}-{end}'
    data=DEST/file
    result=subprocess.run(['curl','-fsSL','--retry','1','--max-time','120','--range',request,
                           '--max-filesize',str(max(8192,length)),'-w','%{http_code} %header{content-range}',
                           '-o',str(data),url],check=True,stdout=subprocess.PIPE,text=True)
    assert result.stdout.lower().startswith('206 bytes '+request+'/') and data.stat().st_size==length
    return dict(offset=start,length=length,sha256=hashlib.sha256(data.read_bytes()).hexdigest())


def block():
    raw=(SRC/'header.bin').read_bytes()
    info,n=header(raw)
    meta=json.loads((ROOT/'evidence/round83/results.json').read_bytes())
    assert hashlib.sha256(raw[:n]).hexdigest()==meta['gguf_header_sha256']
    entries=sorted((pos,name,shape,kind) for name,(shape,kind,pos) in info.items()
                   if name.startswith('double_blocks.0.'))
    assert len(entries)==24
    start=cursor=entries[0][0]
    rows=[]
    for pos,name,shape,kind in entries:
        assert pos==cursor
        if kind==1:
            assert len(shape)==1
            size=2*shape[0]
        else:
            assert len(shape)==2 and shape[1]%256==0
            size=shape[0]*shape[1]//256*{12:144,13:176}[kind]
        rows.append((name.split('.',2)[-1],shape,kind,pos-start,size))
        cursor+=size
    return ((n+31)//32*32+start,cursor-start,rows)


def targets(name):
    side,field=name.split('_',1)
    assert side in ('img','txt')
    base,suffix=field.rsplit('.',1)
    ctx=side=='txt'
    if base=='attn_qkv':
        return [('attn.add_'+k+'_proj' if ctx else 'attn.to_'+k)+'.'+suffix for k in 'qkv']
    mapping={'attn_q_norm':'attn.norm_added_q' if ctx else 'attn.norm_q',
             'attn_k_norm':'attn.norm_added_k' if ctx else 'attn.norm_k',
             'attn_proj':'attn.to_add_out' if ctx else 'attn.to_out.0',
             'mod.linear':'norm1_context.linear' if ctx else 'norm1.linear',
             'mlp.fc1':'ff_context.net.0.proj' if ctx else 'ff.net.0.proj',
             'mlp.fc2':'ff_context.net.2' if ctx else 'ff.net.2'}
    return [mapping[base]+'.'+suffix]


if __name__=='__main__':
    pos,size,rows=block()
    packed=DEST/'block.bin'
    expected='e0527922929b98adc382a0bc69cf4772e454c9d1ee99a775729e7bf619f28d16'
    if not packed.exists():
        fetch(GG,packed.name,pos,size)
    assert packed.stat().st_size==size and hashlib.sha256(packed.read_bytes()).hexdigest()==expected
    result={'packed':dict(offset=pos,length=size,sha256=expected),'samples':{}}
    print('packed',result['packed'],flush=True)
    index=json.loads((SRC/'index.json').read_bytes())['weight_map']
    keys=[key for name,*_ in rows for key in targets(name)]
    assert len(set(keys))==len(keys)==32
    assert set('transformer_blocks.0.'+k for k in keys)=={k for k in index if k.startswith('transformer_blocks.0.')}
    for key in keys:
        name='transformer_blocks.0.'+key
        file=index[name]
        raw=(SRC/(file+'.head')).read_bytes()
        h=int.from_bytes(raw[:8],'little')
        entry=json.loads(raw[8:8+h])[name]
        assert entry['dtype']=='F32'
        start,end=entry['data_offsets']
        length=min(end-start,65536)
        result['samples'][key]=fetch(FULL+file,key+'.raw',8+h+start,length)
        print(key,flush=True)
    (OUT/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
