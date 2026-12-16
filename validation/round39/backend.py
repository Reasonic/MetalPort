import torch


def project(x,w,s,t):
    return torch._scaled_mm(x,w.T,scale_a=s,scale_b=t,out_dtype=torch.float32)
