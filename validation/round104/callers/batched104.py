from flashinfer import BatchDecodeWithPagedKVCacheWrapper
from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper as Decode
import torch


def create(layout):
    assert BatchDecodeWithPagedKVCacheWrapper is Decode
    return Decode(torch.empty(2**20,device='cuda',dtype=torch.uint8),kv_layout=layout)
