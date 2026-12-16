import torch
from torch.nn.functional import scaled_dot_product_attention


def place(q,k,v):
    return q.cuda(),k.cuda(),v.cuda()


def decode(q,k,v):
    return scaled_dot_product_attention(q,k,v,enable_gqa=True)
