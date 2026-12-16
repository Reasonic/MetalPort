import torch


def make_event(timed=False,**kw):
    return torch.cuda.Event(enable_timing=timed,**kw)


def streams():
    return torch.cuda.current_stream(),torch.cuda.default_stream()


def memory(device=None):
    return torch.cuda.memory_allocated(device)


def projected(x,w):
    return torch.nn.functional.linear(x.cuda(),w.cuda())
