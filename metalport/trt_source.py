"""Explicit translation of reviewed two-stage TensorRT plugin source.

The CUDA ABI is (const float *src, float *dst, int count) at each stage.
Only a caller-provided allowlist selects source. Serialized engines and their
embedded code are never loaded here.
"""

import hashlib
import torch
from .runtime import Unsupported


class LinearPlugin:
    """One contiguous FP32 scratch tensor, with the same shape as input/output."""

    def __init__(self, descriptor, *, sources):
        from .compiler.frontend import cuda

        if (
            type(descriptor) is not dict
            or set(descriptor)
            != {"namespace", "name", "version", "source", "workspace"}
            or any(type(v) is not str for v in descriptor.values())
        ):
            raise Unsupported("Expected an explicit plugin descriptor")
        key = tuple(descriptor[k] for k in ("namespace", "name", "version"))
        if key not in sources or descriptor["workspace"] != "one float32 per element":
            raise Unsupported("Unknown plugin or workspace convention")
        code, first, second = sources[key]
        if hashlib.sha256(code.encode()).hexdigest() != descriptor["source"]:
            raise Unsupported("Plugin source mismatch")
        self.stages = (cuda(code, first), cuda(code, second))

    def __call__(self, x, workspace):
        if torch.is_grad_enabled() or torch.is_autocast_enabled("mps"):
            raise Unsupported("Use inference mode without autocast")
        for t in (x, workspace):
            if (
                not isinstance(t, torch.Tensor)
                or not t.is_mps
                or t.dtype != torch.float32
                or not t.is_contiguous()
                or t.storage_offset()
                or t.requires_grad
                or not 0 < t.numel() < 2**31
            ):
                raise Unsupported("Expected dense MPS FP32 storage")
        if x.shape != workspace.shape or x.data_ptr() == workspace.data_ptr():
            raise Unsupported("Expected a separate full-sized plugin workspace")
        output = torch.empty_like(x)
        n = x.numel()
        for kernel, src, dst in zip(self.stages, (x, workspace), (workspace, output)):
            kernel.launch(((n + 31) // 32,), (32,), (src, dst, n))
        return output
