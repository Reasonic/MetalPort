"""FlashInfer single-request calls, with a Transformers attention registration bridge."""
import flashinfer
from flashinfer.prefill import single_prefill_with_kv_cache
from flashinfer.decode import single_decode_with_kv_cache


def serve(module,query,key,value,attention_mask=None,dropout=0.,scaling=None,**kwargs):
    assert not module.training and not dropout and query.size(0)==1 and attention_mask is None
    q=query[0].transpose(0,1)
    if len(q)==1:
        y=flashinfer.single_decode_with_kv_cache(q[0],key[0],value[0],kv_layout='HND',sm_scale=scaling)
        return y[None,None],None
    y=flashinfer.single_prefill_with_kv_cache(q,key[0],value[0],kv_layout='HND',causal=True,sm_scale=scaling)
    return y[None],None
