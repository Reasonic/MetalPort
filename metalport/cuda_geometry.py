"""Optional CUDA counterparts of the geometry kernels, compiled on first use."""
from functools import lru_cache
from pathlib import Path
import torch


@lru_cache(maxsize=8)
def _module(index):
    import cupy as cp
    code = Path(__file__).with_name("geometry.cu").read_text()
    return cp.RawModule(code=code, options=("--std=c++17",))


def launch(name, threads, *args):
    """Keep Torch allocation ownership, device and stream for all CUDA work."""
    import cupy as cp
    import numpy as np
    device = args[0].device
    if device.type != "cuda" or threads <= 0:
        raise ValueError("Expected a CUDA output tensor and nonempty launch")
    with cp.cuda.Device(device.index), cp.cuda.ExternalStream(
            torch.cuda.current_stream(device).cuda_stream, device_id=device.index):
        params = []
        for a in args:
            if isinstance(a, torch.Tensor):
                if a.device != device or not a.is_contiguous():
                    raise ValueError("CUDA geometry expects contiguous, colocated tensors")
                params.append(cp.from_dlpack(a.detach()))
            else:
                params.append(np.int32(a) if type(a) is int else np.float32(a))
        func = _module(device.index).get_function(name)
        func(((threads + 255)//256,), (256,), tuple(params))
