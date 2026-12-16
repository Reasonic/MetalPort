"""Validation-only CUDA-facing entry points under the runner's source root."""
import torch


def call(model, tokens, bf16):
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf16):
        return model(input_ids=tokens,return_dict=False)[0]


def norm(x,residual,weight):
    from mamba_ssm.ops.triton.layernorm import rms_norm_fn
    from flash_attn import flash_attn_func
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        z,carry=rms_norm_fn(x,weight,None,residual=residual,prenorm=True)
        q=z.view(z.shape[0],z.shape[1],-1,16)
        return flash_attn_func(q,q,q,causal=True),carry,z.float().sum(-1)
