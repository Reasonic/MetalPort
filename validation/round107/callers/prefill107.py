from flashinfer import BatchPrefillWithPagedKVCacheWrapper
from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper as Prefill
import torch


def create(layout):
    assert BatchPrefillWithPagedKVCacheWrapper is Prefill
    return Prefill(torch.empty(2**20,device='cuda',dtype=torch.uint8),kv_layout=layout)
