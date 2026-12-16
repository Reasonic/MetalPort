"""Bounded public byte ranges only. Validate both the server offset and the length."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'validation/round83'))
from metadata import SRC,header

DEST=ROOT/'.cache/round84'
OUT=ROOT/'outputs/round84'
GG='https://huggingface.co/jayn7/HunyuanVideo-1.5_T2V_480p-GGUF/resolve/6aac325460d2f2cfe49ad8fb71f5ed2e4f1c5e24/480p/hunyuanvideo1.5_480p_t2v-Q4_K_M.gguf'
FULL='https://huggingface.co/hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v/resolve/286be7ce72277246578a3e3cc2487e95ddae5bcf/transformer/'


def fetch(url,file,start,length):
    assert 0<length<=1048576 and start>=0
    end=start+length-1
    request=f'{start}-{end}'
    data=DEST/file
    result=subprocess.run(['curl','-fsSL','--retry','1','--max-time','30','--range',request,
                           '--max-filesize',str(length),'-w','%{http_code} %header{content-range}',
                           '-o',str(data),url],check=True,capture_output=True,text=True)
    assert result.stdout.lower().startswith('206 bytes '+request+'/') and data.stat().st_size==length
    return dict(offset=start,length=length,sha256=hashlib.sha256(data.read_bytes()).hexdigest())


def main():
    index=json.loads((SRC/'index.json').read_bytes())['weight_map']
    info,n=header((SRC/'header.bin').read_bytes())
    base=(n+31)//32*32
    manifest={}
    for i,tag in enumerate(('q','k','v','ff')):
        name='double_blocks.0.img_'+('mlp.fc1.weight' if i==3 else 'attn_qkv.weight')
        key='transformer_blocks.0.'+('ff.net.0.proj.weight' if i==3 else 'attn.to_'+tag+'.weight')
        shape,kind,offset=info[name]
        file=index[key]
        raw=(SRC/(file+'.head')).read_bytes()
        h=int.from_bytes(raw[:8],'little')
        record=json.loads(raw[8:8+h])[key]
        assert shape==(8192 if i==3 else 6144,2048) and kind==(12 if i==3 else 13)
        assert record['shape']==[8192 if i==3 else 2048,2048] and record['dtype']=='F32'
        stride=8*(144 if kind==12 else 176)
        pos=base+offset+(i*2048*stride if i<3 else 0)
        full_pos=8+h+record['data_offsets'][0]
        manifest[tag]=dict(kind=kind,rows=64,width=2048,
            packed=fetch(GG,tag+'.ggufpart',pos,64*stride),
            reference=fetch(FULL+file,tag+'.raw',full_pos,64*2048*4))
        print(tag,kind,flush=True)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    main()
