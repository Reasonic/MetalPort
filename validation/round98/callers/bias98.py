from flashinfer import single_prefill_with_kv_cache, single_decode_with_kv_cache
from flashinfer.quantization import packbits


def run(q,k,v,mask,layout,window):
    opts=dict(pos_encoding_mode='ALIBI',kv_layout=layout,window_left=window,return_lse=True)
    if len(q)==1:
        out,state=single_decode_with_kv_cache(q[0],k,v,**opts)
        return out[None],state[None]
    if mask is not None:
        opts['packed_custom_mask']=packbits(mask.flatten(),'little')
    return single_prefill_with_kv_cache(q,k,v,causal=True,**opts)
