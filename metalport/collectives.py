"""Explicit, synchronous staging of inference collectives in isolated Gloo workers."""
from contextlib import contextmanager
from hashlib import sha256
import threading
from unittest.mock import patch

import torch
import torch.distributed as dist

from .runtime import Unsupported, record
from .sharding import _group


_lock = threading.Lock()


def _storage(t):
    return t.untyped_storage().data_ptr()


def _eligible(t):
    return (type(t) is torch.Tensor and not t.is_nested and t.layout == torch.strided
            and t.device.type in ('mps', 'cpu') and t.is_contiguous() and not t.is_neg()
            and t.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and not t.requires_grad and 0 < t.numel() < 2**30
            and (not t.is_inference() or torch.is_inference_mode_enabled()))


@contextmanager
def staged_gloo():
    """Bridge all_reduce(SUM) and equal-size all_gather on the default group.

    Use one serial inference thread per dedicated process on every rank. This
    context temporarily changes torch.distributed module attributes. Enter
    before any direct function imports. Discard the group on transport failure.
    """
    _, size, group = _group()
    if not _lock.acquire(blocking=False):
        raise Unsupported("A staged collective scope is already active")
    try:
        reduce_fn, gather_fn = dist.all_reduce, dist.all_gather
        failed = False

        def execute(name, x, targets, valid):
            nonlocal failed
            if failed or not dist.is_initialized() or dist.group.WORLD is not group():
                raise Unsupported("Rebuild the Gloo group and staging scope")
            valid = valid and not torch.is_grad_enabled() and _eligible(x)
            if valid and name == 'gather':
                valid = (type(targets) is list and len(targets) == size
                         and all(_eligible(t) and t.device == x.device and t.shape == x.shape
                                 and t.dtype == x.dtype for t in targets)
                         and len({_storage(t) for t in [x, *targets]}) == size + 1)
            # A common fixed-width preflight catches order, dtype, shape and
            # allocation failures before issuing a variable-size collective.
            error = None
            with torch.inference_mode(False), torch.no_grad():
                token = bytes(32)
                if valid:
                    try:
                        cpu = x.detach().to('cpu', copy=True)
                        if name == 'gather':
                            dest = [torch.empty_like(cpu) for _ in range(size)]
                        token = sha256(str((name, tuple(x.shape), x.dtype)).encode()).digest()
                    except Exception as exc:
                        error = exc
                header = torch.tensor(list(token), dtype=torch.uint8, device='cpu')
                headers = [torch.empty_like(header) for _ in range(size)]
                try:
                    gather_fn(headers, header)
                    if not any(token) or any(not torch.equal(t, header) for t in headers):
                        raise Unsupported("Incompatible synchronous Gloo inference calls") from error
                    if name == 'sum':
                        reduce_fn(cpu, op=dist.ReduceOp.SUM)
                        dest = [cpu]
                    else:
                        gather_fn(dest, cpu)
                except Unsupported:
                    raise
                except Exception as exc:
                    failed = True
                    raise Unsupported("Gloo communication failed, discard this group") from exc
            for target, value in zip(targets, dest):
                target.copy_(value)
            record('gloo/staged_' + name)

        def all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
            execute('sum', tensor, [tensor], group is None and async_op is False and op == dist.ReduceOp.SUM)

        def all_gather(tensor_list, tensor, group=None, async_op=False):
            execute('gather', tensor, tensor_list, group is None and async_op is False)

        with patch.object(dist, 'all_reduce', all_reduce), patch.object(dist, 'all_gather', all_gather):
            yield
    finally:
        _lock.release()


def rank_reader(template, read, rank, size):
    """Read local weights from an unsharded CPU state using a sharded template.

    Each field is replicated or split evenly on exactly one axis as declared
    by its local shape. No guessing across flattened or fused projections.
    """
    if (not isinstance(template, torch.nn.Module) or not callable(read)
            or type(rank) is not int or type(size) is not int or not 0 <= rank < size):
        raise Unsupported("Expected a local template, reader and valid rank")
    shapes = {key: tuple(t.shape) for key, t in template.state_dict().items()}

    def get(key):
        if key not in shapes:
            raise Unsupported("Unknown local state field")
        src = read(key)
        shape = shapes[key]
        if (not isinstance(src, torch.Tensor) or not src.is_cpu or src.layout != torch.strided
                or src.is_nested or src.ndim != len(shape) or not src.numel()):
            raise Unsupported("Expected a populated CPU field of matching rank")
        axes = [i for i, n in enumerate(shape) if n != src.size(i)]
        if not axes:
            return src
        if len(axes) != 1 or src.size(axes[0]) != size * shape[axes[0]]:
            raise Unsupported("Expected one evenly sharded dimension")
        axis = axes[0]
        return src.narrow(axis, rank * shape[axis], shape[axis]).contiguous()

    return get
