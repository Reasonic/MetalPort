import torch
from diffusers.quantizers.gguf.utils import dequantize_gguf_tensor


def unpack(weight):
    return dequantize_gguf_tensor(weight)


def project(x,weight):
    return torch.nn.functional.linear(x.cuda(),dequantize_gguf_tensor(weight).float())
