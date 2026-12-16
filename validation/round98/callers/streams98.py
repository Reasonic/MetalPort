import torch

def make():
    return torch.cuda.Stream(),torch.cuda.Stream(),torch.cuda.default_stream()

def current():
    return torch.cuda.current_stream()

def use(stream):
    return torch.cuda.stream(stream)

def clock():
    return torch.cuda.Event(enable_timing=True)

def retain(tensor,stream):
    tensor.record_stream(stream)

def pin(tensor):
    return tensor.pin_memory('cuda')

def transfer(tensor):
    return tensor.cuda(non_blocking=True)


def stats():
    return (torch.cuda.memory_stats(),torch.cuda.memory_allocated(),torch.cuda.memory_reserved(),
            torch.cuda.max_memory_allocated(),torch.cuda.memory.max_memory_reserved())


def reset():
    torch.cuda.reset_peak_memory_stats()


def empty():
    torch.cuda.empty_cache()
