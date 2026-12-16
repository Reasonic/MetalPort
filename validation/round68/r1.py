"""Fetch and verify only the DeepSeek-R1 layer 3 slices used in this test."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=ROOT/'.cache/round68'
sys.path.insert(1,str(ROOT/'validation/round62'))
from data import ATTN,DT,extract,names

REV='56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad'
URL=f'https://huggingface.co/deepseek-ai/DeepSeek-R1/resolve/{REV}/'


def route(x,state):
    raw=F.linear(x,state['weight'].float()).sigmoid()
    ranked=raw+state['bias']
    groups=ranked.view(-1,8,32).topk(2,dim=2).values.sum(-1).topk(4).indices
    keep=torch.zeros(len(x),8,dtype=torch.bool).scatter_(1,groups,True).repeat_interleave(32,1)
    ids=ranked.masked_fill(~keep,-torch.inf).topk(8).indices
    coeff=raw.gather(1,ids)
    return ids,coeff/coeff.sum(-1,keepdim=True)*2.5


def prepare(fetch=False,full=False):
    lock=json.loads((HERE/'ranges.json').read_bytes())
    def read(label,remote,start=0,length=None):
        dest=BASE/label
        if not dest.exists() and fetch:
            args=[] if length is None else ['--range',f'{start}-{start+length-1}']
            url=URL+remote+('' if not args else '?part=mp68'+label)
            subprocess.run(['curl','--proto','=https','-fsSL','--connect-timeout','15',
                            '--max-time','120','--retry','2','--max-filesize',str(length or 16000000),
                            *args,url,'-o',str(dest)],check=True)
        raw=dest.read_bytes()
        if length is not None:
            assert len(raw)==length
        entry=dict(shard=remote,start=start,length=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        assert entry==lock[label]
        return raw
    cfg=json.loads(read('config.json','config.json'))
    assert (cfg['model_type'],cfg['n_routed_experts'],cfg['hidden_size'],cfg['moe_intermediate_size'],
            cfg['n_group'],cfg['topk_group'],cfg['num_experts_per_tok'],cfg['routed_scaling_factor'],
            cfg['scoring_func'],cfg['quantization_config']['weight_block_size'])==(
            'deepseek_v3',256,7168,2048,8,4,8,2.5,'sigmoid',[128,128])
    idx=json.loads(read('model.safetensors.index.json','model.safetensors.index.json'))['weight_map']
    head={}
    for i in range(1,5):
        shard=f'model-{i:05}-of-000163.safetensors'
        raw=read(f'h{i}.bin',shard,0,1048576)
        end=8+int.from_bytes(raw[:8],'little')
        assert end<=len(raw)
        for k,v in json.loads(raw[8:end]).items():
            if k.startswith('model.layers.3.'):
                assert idx[k]==shard
                a,b=v['data_offsets']
                head[k]=(shard,a+end,b+end,DT[v['dtype']],v['shape'])
    def fields(label,mapping,size):
        keys=list(mapping.values())
        shard,a=head[keys[0]][:2]
        tail=keys[-1]
        b=head.get(tail+'_scale_inv',head[tail])[2]
        assert b-a==size and all(head[k][0]==shard for k in keys)
        return extract(head,read(label,shard,a,size),a,mapping)
    gate=fields('gate.bin',{'weight':'model.layers.3.mlp.gate.weight',
                            'bias':'model.layers.3.mlp.gate.e_score_correction_bias'},3671040)
    def expert(i):
        keys=names('shared_experts' if i==-1 else f'experts.{i}')
        return fields(f'e{i}.bin',dict(zip(('w1.weight','w3.weight','w2.weight'),keys)),44050944)
    x=torch.randn(1,7168,generator=torch.Generator().manual_seed(68))
    if fetch or full:
        state=fields('attn.bin',{k+'.weight':'model.layers.3.self_attn.'+v+'.weight'
                                 for k,v in ATTN.items()},187155168)
        norm=fields('norm.bin',{'attn':'model.layers.3.input_layernorm.weight',
                                'ffn':'model.layers.3.post_attention_layernorm.weight'},28672)
        if fetch:
            for label in lock:
                if label.startswith('e') and label.endswith('.bin'):
                    expert(int(label[1:-4]))
        if full:
            return state,norm,gate,expert
    return x,gate,expert


if __name__=='__main__':
    BASE.mkdir(exist_ok=True,parents=True)
    prepare(fetch=True)
