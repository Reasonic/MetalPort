import torch


def make_event(timed=False,**kw):
    return torch.cuda.Event(enable_timing=timed,**kw)


def streams():
    return torch.cuda.current_stream(),torch.cuda.default_stream()


def memory(device=None):
    return torch.cuda.memory_allocated(device)


def projected(x,w):
    return torch.nn.functional.linear(x.cuda(),w.cuda())


def roundtrip(src, dst):
    q=torch.cuda.current_stream()
    temp=src.cuda(non_blocking=True)
    dst.copy_(temp,non_blocking=True)
    temp.record_stream(q)
    return q.record_event(),temp


def pin(src):
    return src.pin_memory('cuda:0')
