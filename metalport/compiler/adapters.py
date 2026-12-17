"""Inference-only adapters for calls from a transformed project."""

import math
import torch
from torch import distributed as dist
from ..runtime import record
from .._compiler_state import enabled
from .ir import require


class LigerRMSNormFunction:
    @staticmethod
    def apply(x, weight, eps):
        require(
            enabled()
            and x.is_mps
            and weight.is_mps
            and not torch.is_grad_enabled()
            and x.shape[-1:] == weight.shape
            and type(eps) is float
            and eps > 0
        )
        z = x.float()
        record("compiler/rms_norm")
        return ((z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * weight).to(
            x.dtype
        )


class _COO:
    """Bounded dense storage for small scalar COO reductions and products."""

    is_sparse = True

    def __init__(self, data):
        self.data = data

    def to_dense(self):
        return self.data

    def __iter__(self):
        for matrix in self.data:
            yield _COO(matrix)


def coo(indices, values, size, *, check_invariants=None):
    shape = tuple(size)
    require(
        2 <= len(shape) <= 3
        and all(type(d) is int and d > 0 for d in shape)
        and math.prod(shape) <= 2**24
        and values.ndim == 1
        and values.numel() <= 2**24
        and indices.shape == (len(shape), values.numel())
        and indices.dtype == torch.long
        and indices.is_mps
        and values.is_mps
        and not torch.is_grad_enabled()
        and values.dtype in (torch.float32, torch.float16),
        "Expected bounded MPS COO",
    )
    offsets = torch.zeros_like(indices[0])
    valid = indices >= 0
    for i, d in enumerate(shape):
        valid[i] &= indices[i] < d
        offsets = offsets * d + indices[i]
    require(valid.all().item(), "Invalid COO index")
    data = values.new_zeros(math.prod(shape))
    data.scatter_add_(0, offsets, values)
    record("compiler/coo_dense")
    return _COO(data.reshape(shape))


class _Work:
    def wait(self):
        return True


def reduce_one(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
    require(
        group is None and op == dist.ReduceOp.SUM and tensor.is_mps and not torch.is_grad_enabled()
    )
    record("compiler/single_rank_sum")
    return _Work() if async_op else None


def select(fn, state):
    if state is None or state.device != "mps" or not enabled() or state.training:
        return fn
    if fn is torch.sparse_coo_tensor:

        def create(*args, **kwargs):
            values = args[1] if len(args) > 1 else kwargs.get("values")
            if isinstance(values, torch.Tensor) and values.is_mps:
                return coo(*args, **kwargs)
            return fn(*args, **kwargs)

        return create
    if fn is torch.sparse.mm or fn is torch.sparse.sum:

        def apply(a, *args, **kwargs):
            if not isinstance(a, _COO):
                return fn(a, *args, **kwargs)
            if fn is torch.sparse.mm:
                return torch.mm(a.data, *args, **kwargs)
            return _COO(torch.sum(a.data, *args, **kwargs))

        return apply
    if dist.is_initialized():
        return fn
    if fn is torch.cuda.set_device:

        def device(index):
            require(type(index) is int and index == 0, "Only device zero is available")

        return device
    if fn is dist.init_process_group:

        def init(backend, *, rank, world_size, timeout=None):
            require(
                backend == "nccl"
                and rank == 0
                and world_size == 1
                and not getattr(state, "single_rank", False),
                "Only explicit single-rank inference is supported",
            )
            state.single_rank = True
            record("compiler/single_rank")

        return init
    if getattr(state, "single_rank", False):
        if fn is dist.is_initialized:
            return lambda: True
        if fn is dist.get_rank:
            return lambda: 0
        if fn is dist.get_world_size:
            return lambda: 1
        if fn is dist.all_reduce:
            return reduce_one
    return fn
