"""Check each mapping against pinned shape metadata and held-out tensor values."""
from collections import Counter
import json
import hashlib
import numpy as np
from weights import SRC,ROOT,OUT,DEST,header,targets,fetch,GG,FULL


def names(key):
    stem,suffix=key.rsplit('.',1)
    if stem.startswith('double_blocks.'):
        _,idx,tail=key.split('.',2)
        return ['transformer_blocks.'+idx+'.'+name for name in targets(tail)]
    if stem.startswith('txt_in.individual_token_refiner.blocks.'):
        idx,tail=stem.split('.',3)[-1].split('.',1)
        base='context_embedder.token_refiner.refiner_blocks.'+idx+'.'
        if tail=='self_attn_qkv':
            return [base+'attn.to_'+k+'.'+suffix for k in 'qkv']
        m={'mlp.fc1':'ff.net.0.proj','mlp.fc2':'ff.net.2','adaLN_modulation.1':'norm_out.linear',
           'self_attn_proj':'attn.to_out.0','norm1':'norm1','norm2':'norm2'}
        return [base+m[tail]+'.'+suffix]
    text='context_embedder.time_text_embed.'
    m={'img_in.proj':'x_embedder.proj','cond_type_embedding':'cond_type_embed',
       'txt_in.input_embedder':'context_embedder.proj_in','byt5_in.layernorm':'context_embedder_2.norm',
       'vision_in.proj.0':'image_embedder.norm_in','vision_in.proj.4':'image_embedder.norm_out',
       'vision_in.proj.1':'image_embedder.linear_1','vision_in.proj.3':'image_embedder.linear_2',
       'final_layer.linear':'proj_out','final_layer.adaLN_modulation.1':'norm_out.linear'}
    for i in ('1','2','3'):
        m['byt5_in.fc'+i]='context_embedder_2.linear_'+i
    for digit,i in [('0','1'),('2','2')]:
        m['time_in.mlp.'+digit]='time_embed.timestep_embedder.linear_'+i
        m['txt_in.t_embedder.mlp.'+digit]=text+'timestep_embedder.linear_'+i
        m['txt_in.c_embedder.linear_'+i]=text+'text_embedder.linear_'+i
    return [m[stem]+'.'+suffix]


def main():
    raw=(SRC/'header.bin').read_bytes()
    info,n=header(raw)
    base=(n+31)//32*32
    prev=json.loads((ROOT/'evidence/round83/results.json').read_bytes())
    assert hashlib.sha256(raw[:n]).hexdigest()==prev['gguf_header_sha256']
    index=json.loads((SRC/'index.json').read_bytes())['weight_map']
    metadata={}
    for file in set(index.values()):
        raw=(SRC/(file+'.head')).read_bytes()
        h=int.from_bytes(raw[:8],'little')
        assert hashlib.sha256(raw[:8+h]).hexdigest()==prev['safetensors_header_sha256'][file]
        for key,entry in json.loads(raw[8:8+h]).items():
            if key!='__metadata__':
                assert index[key]==file and entry['dtype']=='F32'
                metadata[key]=(entry['shape'],8+h+entry['data_offsets'][0])
    mapping={}
    cursor=base
    sizes=Counter()
    for key,(shape,kind,start) in sorted(info.items(),key=lambda kv:kv[1][2]):
        out=names(key)
        assert shape[0]%len(out)==0 and cursor==base+start
        size=int(np.prod(shape))
        if kind in (12,13):
            assert shape[-1]%256==0
            length=size//256*{12:144,13:176}[kind]
        else:
            length=size*{0:4,1:2}[kind]
        cursor+=length
        sizes[key.split('.')[1] if key.startswith('double_blocks.') else 'other']+=length
        for target in out:
            assert target not in mapping and metadata[target][0]==[shape[0]//len(out),*shape[1:]],target
            mapping[target]=(key,out.index(target),len(out))
    assert set(mapping)==set(metadata)==set(index) and cursor==prev['gguf_bytes']
    print(len(mapping),max(v for k,v in sizes.items() if k!='other'),flush=True)
    checks={}
    for target in ('norm_out.linear.bias','norm_out.linear.weight','transformer_blocks.53.attn.norm_q.weight',
                   'context_embedder.token_refiner.refiner_blocks.1.attn.to_k.bias'):
        key,part,count=mapping[target]
        shape,kind,start=info[key]
        assert kind==1
        offset=base+start
        swapped=target.startswith('norm_out.linear.')
        width=int(np.prod(shape))//count
        offset+=part*width*2
        total=min(4096,width//2 if swapped else width)
        selected=offset+width if swapped else offset
        packed=fetch(GG,target+'.half',selected,2*total)
        raw=fetch(FULL+index[target],target+'.float',metadata[target][1],4*total)
        original=np.fromfile(DEST/(target+'.float'),np.float32)
        def compare(extension):
            arr=np.fromfile(DEST/(target+extension),np.float16).astype(np.float32)
            return float(np.linalg.norm(arr-original)/np.linalg.norm(original))
        diff=compare('.half')
        assert diff<.002,(target,diff)
        row=dict(reference=raw,packed=packed,relative_error=diff)
        if swapped:
            row['unswapped']=fetch(GG,target+'.unswapped',offset,2*total)
            row['without_swap']=compare('.unswapped')
            assert row['without_swap']>.1
        print(target,diff,row.get('without_swap'),flush=True)
        checks[target]=row
    result=dict(packed=len(info),mapped=len(mapping),sizes=sizes,checks=checks,
                mapping_sha256=hashlib.sha256(json.dumps(mapping,sort_keys=True).encode()).hexdigest())
    (OUT/'mapping.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
