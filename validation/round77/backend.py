import torch


def allocate(x):
    return torch.empty(x.shape,dtype=x.dtype,device='cpu',pin_memory=True)


def pin(x):
    return x.pin_memory('cuda:0')


def pinned(x):
    return x.is_pinned(device='cuda')


def transfer(x,out):
    y=x.cuda(non_blocking=True)
    out.copy_(y,non_blocking=True)
    return y
