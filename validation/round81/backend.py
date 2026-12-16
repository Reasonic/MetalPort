import torch
import torch.nn.functional as F


def functional(x,p,v):
    return F.pad(x,p,value=v)


def constant(x,p,v):
    return torch.constant_pad_nd(x,p,v)
