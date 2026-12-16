"""CUDA-style inference code. No imports or conditionals for MetalPort."""
from pathlib import Path

import cupy as cp
import torch
from torch.nn.attention.flex_attention import flex_attention

import block123
import paired123
import project123

x=torch.arange(512,device='cuda',dtype=torch.float32).reshape(32,16)/512.
u,v=paired123.ops.split_features(x,.125)
z=project123.ops.apply(u)
a=cp.from_dlpack((z*1024).int())
b=cp.empty_like(a)
src=Path(__file__).with_name('split.cu').read_text()
cp.RawKernel(src,'split')((1,),(512,),(a,b))
weights=torch.arange(768,device='cuda',dtype=torch.float32).reshape(16,48)%5/16.
lhs=(torch.from_dlpack(b).float()/1024.).bfloat16()
dst=torch.empty(32,48,device='cuda')
block123.matmul[(2,3)](lhs,weights.bfloat16(),dst,K=16,N=48,T=16,num_warps=1)
t=torch.arange(512)
lane=t%32
k=torch.where(lane<16,t^7,torch.where(lane>=19,t-3,t))
gold=(((x.cpu()*.125*.125+1)*1024).int().flatten()[k].float()/1024).reshape(32,16)
gold=gold.bfloat16().float()@weights.cpu()
torch.testing.assert_close(gold,dst.cpu(),rtol=0,atol=0)
q=dst.view(1,1,32,48)
bias=v.flatten()[:13]


def relative(s,b,h,i,j):
    return s+bias[(i-j)%13]


out=flex_attention(q,q,q,score_mod=relative)
idx=torch.arange(32)
scores=gold@gold.T*(48**-.5)+bias.cpu()[(idx[:,None]-idx)%13]
torch.testing.assert_close(out.cpu()[0,0],scores.softmax(-1)@gold,rtol=2.e-5,atol=2.e-6)
print('Verified',tuple(out.shape))
