import torch
from flashinfer import segment_packbits, BatchPrefillWithPagedKVCacheWrapper
from flashinfer.quantization import segment_packbits as pack


def create(layout):
    assert segment_packbits is pack
    return BatchPrefillWithPagedKVCacheWrapper(torch.empty(2**20,device='cuda',dtype=torch.uint8),
                                              kv_layout=layout,batch_invariant=True)
