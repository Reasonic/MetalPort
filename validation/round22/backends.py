"""Test-only attention backends for two unmodified local Transformers checkpoints."""
import torch


def flash(module, q, k, v, attention_mask=None, dropout=0., scaling=None, **kw):
    from flash_attn import flash_attn_func, flash_attn_varlen_qkvpacked_func
    assert not module.training and not dropout and q.device.type==k.device.type==v.device.type=='mps'
    q, k, v = [t.transpose(1, 2) for t in (q,k,v)]
    if module.is_causal:
        assert attention_mask is None
        return flash_attn_func(q,k,v,causal=True,softmax_scale=scaling), None
    packed = torch.stack([t.reshape(-1,*t.shape[2:]) for t in (q,k,v)],1)
    seq = torch.arange(0, (len(q)+1)*q.shape[1], q.shape[1], dtype=torch.int32, device=q.device)
    out = flash_attn_varlen_qkvpacked_func(packed,seq,q.shape[1],softmax_scale=scaling)
    return out.view_as(q), None


def xops(module, q, k, v, attention_mask=None, dropout=0., scaling=None, **kw):
    from xformers.ops import memory_efficient_attention as attend, fmha
    assert not module.training and not dropout and q.device.type==k.device.type==v.device.type=='mps'
    q, k, v = [t.transpose(1, 2) for t in (q,k,v)]
    if module.is_causal:
        assert attention_mask is None
        groups = k.shape[2]
        grouped = q.unflatten(2,(groups,-1))
        keys,values = [t.unsqueeze(3).expand_as(grouped) for t in (k,v)]
        y = attend(grouped,keys,values,fmha.LowerTriangularFromBottomRightMask(),scale=scaling)
        return y.flatten(2,3),None
    mask = fmha.BlockDiagonalMask.from_seqlens([q.shape[1]]*len(q))
    packed = [t.flatten(0,1)[None] for t in (q,k,v)]
    return attend(*packed,attn_bias=mask,scale=scaling).view_as(q),None
