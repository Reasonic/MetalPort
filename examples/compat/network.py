"""A CUDA-oriented self-attention block with a FlashAttention dependency."""
from torch import nn
from flash_attn import flash_attn_func


class TinyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(64, 192, bias=False)

    def forward(self, x):
        b,t,_ = x.shape
        q,k,v = self.project(x).view(b,t,3,2,32).unbind(2)
        return flash_attn_func(q,k,v,causal=True).reshape(b,t,64)
