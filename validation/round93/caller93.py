"""Separate the existing cache from the new token in each decode layer."""
from flashinfer.prefill import single_prefill_with_kv_cache
from flashinfer.decode import single_decode_with_kv_cache
from flashinfer import merge_state
from flashinfer.cascade import merge_states, merge_state_in_place


def serve(module,query,key,value,attention_mask=None,dropout=0.,scaling=None,**kwargs):
    assert not module.training and not dropout and query.size(0)==1 and attention_mask is None
    q=query[0].transpose(0,1)
    if len(q)==1:
        states=[]
        for seg in (slice(None,-1),slice(-1,None)):
            v,s=single_decode_with_kv_cache(q[0],key[0,:,seg],value[0,:,seg],
                                             kv_layout='HND',sm_scale=scaling,return_lse=True)
            states.extend((v[None],s[None]))
        y,_=merge_state(*states)
    else:
        y,_=single_prefill_with_kv_cache(q,key[0],value[0],kv_layout='HND',causal=True,
                                          sm_scale=scaling,return_lse=True)
    return y[None],None
