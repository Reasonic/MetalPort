from flashinfer import single_prefill_with_kv_cache, single_decode_with_kv_cache
from flashinfer.quantization import packbits


def run(q,k,v,mask,layout,window,scale,cap):
    kwargs=dict(pos_encoding_mode='ALIBI',kv_layout=layout,window_left=window,
                sm_scale=scale,logits_soft_cap=cap,return_lse=True)
    if len(q)==1:
        o,s=single_decode_with_kv_cache(q[0],k,v,**kwargs)
        return o[None],s[None]
    if mask is not None:
        kwargs['packed_custom_mask']=packbits(mask.flatten(),'little')
    return single_prefill_with_kv_cache(q,k,v,causal=True,**kwargs)
