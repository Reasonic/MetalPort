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
_scope = threading.local()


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


def _buckets(inputs, outputs, world):
    # Also allow disjoint slices of a flat parameter buffer. The preflight
    # checks the logical layout, independent of peer storage addresses.
    if type(inputs) is not list or not 0<len(inputs)<=4096:
        return False
    if outputs is not None and not (type(outputs) is list and len(outputs)==world and
            all(type(row) is list and len(row)==len(inputs) for row in outputs)):
        return False
    first=inputs[0]
    spans=[]
    total=0
    for row in (inputs, *(outputs or ())):
        for index,t in enumerate(row):
            if (not _eligible(t,tokens=True) or t.dtype!=first.dtype or t.device!=first.device
                    or t.shape!=inputs[index].shape):
                return False
            start=t.storage_offset()
            total+=t.numel()
            spans.append((_storage(t), start, start+t.numel()))
    if total>=2**30:
        return False
    spans.sort()
    return all(a!=b or end<=start for (a,_,end),(b,start,_) in zip(spans,spans[1:]))


@contextmanager
def staged_gloo():
    """Bridge synchronous inference collectives on the default Gloo group.

    Supports sum/min/max/product, floating averages, signed integer bitwise
    reductions, coalesced reduce and gather, variable-row list gathers, equal-sized
    tensor gathers, broadcast, rooted reduce/gather/scatter, list and tensor reduce-scatter, and all-to-all
    in list or concatenated form. Gather, broadcast and exchange
    and reductions also accept int32 and int64 token buffers.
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
        collect_fn, distribute_fn = dist.gather, dist.scatter

        reductions = {"product": dist.ReduceOp.PRODUCT, "avg": dist.ReduceOp.AVG,
                      "sum": dist.ReduceOp.SUM, "min": dist.ReduceOp.MIN, "max": dist.ReduceOp.MAX,
                      "band": dist.ReduceOp.BAND, "bor": dist.ReduceOp.BOR, "bxor": dist.ReduceOp.BXOR}

        def execute(name, x, targets, valid, root=None, splits=None):
            nonlocal failed
            if failed or not dist.is_initialized() or dist.group.WORLD is not group():
                raise Unsupported("Rebuild the Gloo group and staging scope")
            listed = name=='exchange_list'
            exchange = listed or name=='all_to_all'
            scatter = name.startswith("scatter_")
            rooted = name.startswith("root_reduce_")
            bucket = name.startswith("bucket_")
            collect_bucket = name == "bucket_gather"
            reduce = scatter or rooted or name in reductions or (bucket and not collect_bucket)
            reduction = name.rsplit("_", 1)[-1]
            tokens = reduce or name in ("gather", "gather_into", "broadcast", "collect", "distribute")
            valid = valid and not torch.is_grad_enabled()
            if bucket:
                valid = valid and _buckets(x, targets if collect_bucket else None, size)
                if valid:
                    parts=x
                    x=parts[0]
            elif listed:
                valid = valid and _exchange_lists(x, targets, size)
                if valid:
                    parts=x
                    x=parts[0]
                    outgoing=[len(t) for t in parts]
                    incoming=[len(t) for t in targets]
            else:
                valid = valid and _eligible(x, exchange=exchange or name == "gather", tokens=tokens)
            if valid and reduction in ("band", "bor", "bxor"):
                valid = x.dtype in (torch.int32, torch.int64)
            if valid and reduction == "avg":
                valid = x.is_floating_point()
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
                         and all(_eligible(t, exchange=True) and t.device == x.device
                                 and t.ndim == x.ndim and t.shape[1:] == x.shape[1:]
                                 and t.dtype == x.dtype for t in targets)
                         and targets[rank].shape == x.shape
                         and len({_storage(t) for t in [x, *targets] if t.numel()})
                         == sum(1 for t in [x, *targets] if t.numel())
                         and size * max(t.numel() for t in targets) < 2**30)
            if valid and (name == "gather_into" or scatter):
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
                        if bucket:
                            cpu = torch.cat([t.detach().cpu().reshape(-1) for t in parts])
                            if collect_bucket:
                                dest = [torch.empty_like(cpu) for _ in range(size)]
                                targets = [t for row in targets for t in row]
                        elif listed:
                            cpu = torch.cat([t.detach().cpu() for t in parts])
                        else:
                            cpu = x.detach().to('cpu', copy=True)
                        # Gloo has no native AVG. Accumulate reduced precision
                        # floats in FP32, then round only the final result.
                        if reduce and reduction in ("avg","product") and cpu.is_floating_point():
                            cpu=cpu.float()
                        if name == "collect":
                            dest = [torch.empty_like(cpu) for _ in targets]
                        elif name == "distribute":
                            packets = ([t.detach().to("cpu", copy=True) for t in splits]
                                       if rank == root else None)
                        if name == 'gather_into':
                            result = torch.empty(target.shape, dtype=x.dtype, device='cpu')
                            dest = list(result.view(size, *x.shape).unbind())
                        layout = tuple(target.shape) if name == "gather_into" or scatter else ()
                        if bucket:
                            layout=tuple(tuple(t.shape) for t in parts)
                        if name == "gather":
                            # Agree on *every* rank shape before the data
                            # collective. Gloo receives equal-size packets.
                            layout = tuple(tuple(t.shape) for t in targets)
                            packet = torch.zeros(max(1, max(t.numel() for t in targets)),
                                                 dtype=x.dtype, device="cpu")
                            packet[:cpu.numel()].copy_(cpu.reshape(-1))
                            cpu = packet
                            dest = [torch.empty_like(cpu) for _ in range(size)]
                        if exchange:
                            result=torch.empty((sum(incoming), *x.shape[1:]),dtype=x.dtype,device='cpu')
                            counts=torch.tensor(outgoing+incoming,dtype=torch.int64,device='cpu')
                            peers=[torch.empty_like(counts) for _ in range(size)]
                        shape=tuple(x.shape[1:] if exchange or name == "gather" else x.shape)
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
                    elif name == "collect":
                        collect_fn(cpu, gather_list=dest if rank == root else None, dst=root)
                    elif name == "distribute":
                        distribute_fn(cpu, scatter_list=packets, src=root)
                        dest = [cpu]
                    elif reduce:
                        op = reductions["sum" if reduction=="avg" else reduction]
                        reduce_fn(cpu, op=op)
                        if reduction=="avg":
                            cpu.div_(size)
                        cpu=cpu.to(dtype=x.dtype)
                        # Only the root receives a copy for dist.reduce.
                        dest = [] if rooted and rank != root else [
                            cpu.view(size, *target.shape)[rank] if scatter else cpu
                        ]
                    elif name == 'broadcast':
                        broadcast_fn(cpu, src=root)
                        dest = [cpu]
                    else:
                        gather_fn(dest, cpu)
                        if name == 'gather_into':
                            dest = [result]
                        elif name == 'gather':
                            dest = [buf[:t.numel()].view(t.shape)
                                    for buf, t in zip(dest, targets, strict=True)]
                    if bucket:
                        widths=[t.numel() for t in parts]
                        dest=[part.view(t.shape) for buf in dest
                              for part,t in zip(buf.split(widths),parts,strict=True)]
                except Unsupported:
                    raise
                except Exception as exc:
                    failed = True
                    raise Unsupported("Gloo communication failed, discard this group") from exc
            for target, value in zip(targets, dest, strict=True):
                target.copy_(value)
            record('gloo/staged_' + name)

        def operation(op):
            for name, candidate in reductions.items():
                if type(op) is type(candidate) and op == candidate:
                    return name
            return ""

        def default_group(group):
            return group is None or group is dist.group.WORLD

        def all_reduce_coalesced(tensors, op=dist.ReduceOp.SUM, group=None, async_op=False):
            kind=operation(op)
            execute("bucket_"+kind,tensors,tensors,
                    default_group(group) and async_op is False and bool(kind))

        def all_gather_coalesced(output_tensor_lists, input_tensor_list, group=None, async_op=False):
            execute("bucket_gather",input_tensor_list,output_tensor_lists,
                    output_tensor_lists is not None and default_group(group) and async_op is False)

        def all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
            kind = operation(op)
            execute(kind, tensor, [tensor], default_group(group) and async_op is False and bool(kind))

        def resolved_root(root, group, async_op, group_rank):
            if not default_group(group) or async_op is not False:
                return None
            if group_rank is not None:
                if root is not None or group is None:
                    return None
                root=group_rank
            return root if type(root) is int and 0<=root<size else None

        def valid_list(tensor, items, root):
            if rank != root:
                return items is None or (type(items) is list and not items)
            return (
                type(items) is list and len(items) == size
                and _eligible(tensor, tokens=True) and size * tensor.numel() < 2**30
                and all(_eligible(t, tokens=True) and t.device == tensor.device
                        and t.dtype == tensor.dtype and t.shape == tensor.shape for t in items)
                and len({_storage(t) for t in [tensor, *items]}) == size + 1
            )

        def reduce(tensor, dst=None, op=dist.ReduceOp.SUM, group=None, async_op=False, group_dst=None):
            kind = operation(op)
            dst = resolved_root(dst, group, async_op, group_dst)
            valid = dst is not None and bool(kind)
            execute("root_reduce_" + kind, tensor,
                    [tensor] if valid and rank == dst else [], valid, root=dst)

        def gather(tensor, gather_list=None, dst=None, group=None, async_op=False, group_dst=None):
            dst = resolved_root(dst, group, async_op, group_dst)
            valid = dst is not None and valid_list(tensor, gather_list, dst)
            execute("collect", tensor, gather_list if valid and rank == dst else [], valid, root=dst)

        def scatter(tensor, scatter_list=None, src=None, group=None, async_op=False, group_src=None):
            src = resolved_root(src, group, async_op, group_src)
            valid = src is not None and valid_list(tensor, scatter_list, src)
            execute("distribute", tensor, [tensor], valid, root=src, splits=scatter_list)

        def all_gather(tensor_list, tensor, group=None, async_op=False):
            execute('gather', tensor, tensor_list, default_group(group) and async_op is False)

        def all_gather_into_tensor(output_tensor, input_tensor, group=None, async_op=False):
            execute('gather_into', input_tensor, [output_tensor], default_group(group) and async_op is False)

        def reduce_scatter_tensor(output, input, op=dist.ReduceOp.SUM, group=None, async_op=False):
            kind = operation(op)
            execute("scatter_" + kind, input, [output],
                    default_group(group) and async_op is False and bool(kind))

        def reduce_scatter(output, input_list, op=dist.ReduceOp.SUM, group=None, async_op=False):
            kind = operation(op)
            valid = (default_group(group) and async_op is False and bool(kind)
                     and type(input_list) is list and len(input_list) == size
                     and _eligible(output, tokens=True) and output.numel() * size < 2**30
                     and all(_eligible(t, tokens=True) and t.dtype == output.dtype
                             and t.shape == output.shape and t.device == output.device
                             and _storage(t) != _storage(output) for t in input_list))
            try:
                stacked = torch.stack(input_list) if valid else None
            except RuntimeError:
                valid, stacked = False, None
            execute("scatter_list_" + kind, stacked, [output], valid)

        def broadcast(tensor, src=None, group=None, async_op=False, group_src=None):
            src = resolved_root(src, group, async_op, group_src)
            execute('broadcast', tensor, [tensor], src is not None, root=src)

        def all_to_all_single(output, input, output_split_sizes=None, input_split_sizes=None,
                              group=None, async_op=False):
            execute('all_to_all', input, [output], default_group(group) and async_op is False,
                    splits=(input_split_sizes,output_split_sizes))

        def all_to_all(output_tensor_list, input_tensor_list, group=None, async_op=False):
            execute('exchange_list', input_tensor_list, output_tensor_list,
                    default_group(group) and async_op is False)

        with patch.multiple(dist, all_reduce_coalesced=all_reduce_coalesced,
                            all_gather_coalesced=all_gather_coalesced, all_to_all=all_to_all, all_reduce=all_reduce, all_gather=all_gather,
                            reduce=reduce, gather=gather, scatter=scatter,
                            all_to_all_single=all_to_all_single,
                            all_gather_into_tensor=all_gather_into_tensor,
                            reduce_scatter_tensor=reduce_scatter_tensor, reduce_scatter=reduce_scatter, broadcast=broadcast):
            _scope.gather = all_gather
            try:
                yield
            finally:
                del _scope.gather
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
