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


def _eligible(t, *, exchange=False, tokens=False):
    return (type(t) is torch.Tensor and not t.is_nested and t.layout == torch.strided
            and t.device.type in ('mps', 'cpu') and t.is_contiguous() and not t.is_neg()
            and (t.dtype in (torch.float32, torch.float16, torch.bfloat16)
                 or (exchange or tokens) and t.dtype in (torch.int32, torch.int64))
            and not t.requires_grad and (exchange or t.numel()>0) and t.numel() < 2**30
            and (not t.is_inference() or torch.is_inference_mode_enabled()))


def _splits(length, sizes, world):
    if sizes is None or type(sizes) in (list,tuple) and len(sizes)==0:
        return None if length%world else [length//world]*world
    if (type(sizes) not in (list,tuple) or len(sizes)!=world or
            not all(type(n) is int and 0<=n<=length for n in sizes) or sum(sizes)!=length):
        return None
    return list(sizes)


def _exchange_lists(parts, outputs, size):
    # A shared input is fine. Reject aliased destinations before staging.
    if not all(type(group) is list and len(group)==size for group in (parts, outputs)):
        return False
    first=parts[0]
    if not all(_eligible(t, exchange=True) and t.ndim and all(t.shape[1:])
               and t.device==first.device and t.dtype==first.dtype and t.shape[1:]==first.shape[1:]
               for t in parts+outputs):
        return False
    if any(sum(t.numel() for t in group)>=2**30 for group in (parts,outputs)):
        return False
    used={_storage(t) for t in parts if t.numel()}
    for t in outputs:
        if t.numel():
            if _storage(t) in used:
                return False
            used.add(_storage(t))
    return True


@contextmanager
def staged_gloo():
    """Bridge synchronous inference collectives on the default Gloo group.

    Supports sum, equal-sized list and tensor gathers, broadcast and
    sum reduce-scatter, and variable-size all-to-all token exchange
    in list or concatenated form. Gather, broadcast and exchange
    also accept int32 and int64 token buffers.
    Gather and reduce-scatter accept stacked or concatenated
    rank slices. Reduce-scatter stages the full sum on each CPU rank.

    Use one serial inference thread per dedicated process on every rank. This
    context temporarily changes torch.distributed module attributes. Enter
    before any direct function imports. Discard the group on transport failure.
    """
    rank, size, group = _group()
    if not _lock.acquire(blocking=False):
        raise Unsupported("A staged collective scope is already active")
    try:
        reduce_fn, gather_fn = dist.all_reduce, dist.all_gather
        failed = False

        broadcast_fn = dist.broadcast
        exchange_fn = dist.all_to_all_single

        def execute(name, x, targets, valid, root=None, splits=None):
            nonlocal failed
            if failed or not dist.is_initialized() or dist.group.WORLD is not group():
                raise Unsupported("Rebuild the Gloo group and staging scope")
            listed = name=='exchange_list'
            exchange = listed or name=='all_to_all'
            tokens = name in ('gather','gather_into','broadcast')
            valid = valid and not torch.is_grad_enabled()
            if listed:
                valid = valid and _exchange_lists(x, targets, size)
                if valid:
                    parts=x
                    x=parts[0]
                    outgoing=[len(t) for t in parts]
                    incoming=[len(t) for t in targets]
            else:
                valid = valid and _eligible(x,exchange=exchange,tokens=tokens)
            if valid and exchange and not listed:
                target, = targets
                valid = (_eligible(target,exchange=True) and x.device==target.device and
                         x.dtype==target.dtype and x.ndim>0 and target.ndim==x.ndim and
                         x.shape[1:]==target.shape[1:] and all(x.shape[1:]) and
                         (not x.numel() or not target.numel() or _storage(x)!=_storage(target)))
                if valid:
                    outgoing=_splits(x.size(0),splits[0],size)
                    incoming=_splits(target.size(0),splits[1],size)
                    valid=outgoing is not None and incoming is not None
            if valid and name == 'gather':
                valid = (type(targets) is list and len(targets) == size
                         and all(_eligible(t,tokens=True) and t.device == x.device and t.shape == x.shape
                                 and t.dtype == x.dtype for t in targets)
                         and len({_storage(t) for t in [x, *targets]}) == size + 1)
            if valid and name in ('gather_into', 'scatter_sum'):
                target, = targets
                valid = (_eligible(target,tokens=tokens) and x.device == target.device
                         and x.dtype == target.dtype and _storage(x) != _storage(target))
                if valid:
                    part, whole = (x, target) if name == 'gather_into' else (target, x)
                    valid = whole.shape == (size, *part.shape) or (
                        part.ndim > 0 and whole.shape == (size * part.size(0), *part.shape[1:]))
            # A common fixed-width preflight catches order, dtype, shape and
            # allocation failures before issuing a variable-size collective.
            error = None
            with torch.inference_mode(False), torch.no_grad():
                token = bytes(32)
                if valid:
                    try:
                        if listed:
                            cpu = torch.cat([t.detach().cpu() for t in parts])
                        else:
                            cpu = x.detach().to('cpu', copy=True)
                        if name == 'gather':
                            dest = [torch.empty_like(cpu) for _ in range(size)]
                        if name == 'gather_into':
                            result = torch.empty(target.shape, dtype=x.dtype, device='cpu')
                            dest = list(result.view(size, *x.shape).unbind())
                        layout = tuple(target.shape) if name in ('gather_into', 'scatter_sum') else ()
                        if exchange:
                            result=torch.empty((sum(incoming), *x.shape[1:]),dtype=x.dtype,device='cpu')
                            counts=torch.tensor(outgoing+incoming,dtype=torch.int64,device='cpu')
                            peers=[torch.empty_like(counts) for _ in range(size)]
                        shape=tuple(x.shape[1:] if exchange else x.shape)
                        token = sha256(str((name, shape, x.dtype, layout, root)).encode()).digest()
                    except Exception as exc:
                        error = exc
                header = torch.tensor(list(token), dtype=torch.uint8, device='cpu')
                headers = [torch.empty_like(header) for _ in range(size)]
                try:
                    gather_fn(headers, header)
                    if not any(token) or any(not torch.equal(t, header) for t in headers):
                        raise Unsupported("Incompatible synchronous Gloo inference calls") from error
                    if exchange:
                        # All ranks inspect the same matrix before sending
                        # data. A local check alone could strand a peer.
                        gather_fn(peers,counts)
                        matrix=torch.stack(peers)
                        if not torch.equal(matrix[:,:size],matrix[:,size:].T):
                            raise Unsupported("Inconsistent all-to-all split sizes")
                        if matrix.count_nonzero():
                            exchange_fn(result,cpu,output_split_sizes=incoming,input_split_sizes=outgoing)
                        dest=result.split(incoming) if listed else [result]
                    elif name in ('sum', 'scatter_sum'):
                        reduce_fn(cpu, op=dist.ReduceOp.SUM)
                        dest = [cpu.view(size, *target.shape)[rank] if name == 'scatter_sum' else cpu]
                    elif name == 'broadcast':
                        broadcast_fn(cpu, src=root)
                        dest = [cpu]
                    else:
                        gather_fn(dest, cpu)
                        if name == 'gather_into':
                            dest = [result]
                except Unsupported:
                    raise
                except Exception as exc:
                    failed = True
                    raise Unsupported("Gloo communication failed, discard this group") from exc
            for target, value in zip(targets, dest, strict=True):
                target.copy_(value)
            record('gloo/staged_' + name)

        def all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
            execute('sum', tensor, [tensor], group is None and async_op is False and op == dist.ReduceOp.SUM)

        def all_gather(tensor_list, tensor, group=None, async_op=False):
            execute('gather', tensor, tensor_list, group is None and async_op is False)

        def all_gather_into_tensor(output_tensor, input_tensor, group=None, async_op=False):
            execute('gather_into', input_tensor, [output_tensor], group is None and async_op is False)

        def reduce_scatter_tensor(output, input, op=dist.ReduceOp.SUM, group=None, async_op=False):
            execute('scatter_sum', input, [output],
                    group is None and async_op is False and op == dist.ReduceOp.SUM)

        def broadcast(tensor, src=None, group=None, async_op=False, group_src=None):
            execute('broadcast', tensor, [tensor],
                    group is None and async_op is False and group_src is None
                    and type(src) is int and 0 <= src < size, root=src)

        def all_to_all_single(output, input, output_split_sizes=None, input_split_sizes=None,
                              group=None, async_op=False):
            execute('all_to_all', input, [output], group is None and async_op is False,
                    splits=(input_split_sizes,output_split_sizes))

        def all_to_all(output_tensor_list, input_tensor_list, group=None, async_op=False):
            execute('exchange_list', input_tensor_list, output_tensor_list,
                    group is None and async_op is False)

        with patch.multiple(dist, all_to_all=all_to_all, all_reduce=all_reduce, all_gather=all_gather,
                            all_to_all_single=all_to_all_single,
                            all_gather_into_tensor=all_gather_into_tensor,
                            reduce_scatter_tensor=reduce_scatter_tensor, broadcast=broadcast):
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
