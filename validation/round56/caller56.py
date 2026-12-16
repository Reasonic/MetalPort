from flashinfer.quantization import packbits
from flashinfer.prefill import single_prefill_with_kv_cache


def compress(mask):
    return packbits(mask.reshape(-1),bitorder='little')


def serve(q,k,v,packed):
    return single_prefill_with_kv_cache(q,k,v,packed_custom_mask=packed)
