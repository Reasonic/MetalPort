"""Opt-in tensor parallel inference using real Gloo collectives and CPU staging."""
import hashlib
import weakref
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F

from .runtime import Unsupported, record


def _interval(width, rank, size):
    if not 0 <= rank < size <= width:
        raise Unsupported("Each rank needs at least one intermediate feature")
    return width * rank // size, width * (rank + 1) // size


def _digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256')


def _read(path, names, rank, size, device, *, scale_names=None, block_size=128, digest=None):
    from safetensors import safe_open

    if (len(names) != 3 or len(set(names)) != 3
            or any(not isinstance(k, str) or not k or '\0' in k for k in names)):
        raise Unsupported("Specify distinct gate, up and down tensor names")
    device = torch.device(device)
    if device.type not in ('mps', 'cpu') or device.index not in (None, 0):
        raise Unsupported("Expected CPU or MPS on the local host")
    sig = _digest(path) if digest is None else digest.copy()
    sig.update('\0'.join(names).encode())
    formats=('F32','F16','BF16')
    if scale_names is not None:
        from .fp8 import _block, load_scaled_weights
        _block(block_size)
        if (not isinstance(scale_names,(tuple,list)) or len(scale_names)!=3
                or any(not isinstance(k,str) or not k or '\0' in k for k in scale_names)
                or len(set(scale_names).union(names))!=6):
            raise Unsupported("Provide three distinct multiplicative scale keys in weight order")
        sig.update(b'\0'+str(block_size).encode()+b'\0'+'\0'.join(scale_names).encode())
        formats=('F8_E4M3','F8_E5M2')
    elif block_size!=128:
        raise Unsupported("Block size requires explicit scale keys")
    with safe_open(str(path), framework='pt', device='cpu') as checkpoint:
        gate, up, down = [checkpoint.get_slice(k) for k in names]
        width, hidden = gate.get_shape()
        if (hidden < 1 or up.get_shape() != [width, hidden] or down.get_shape() != [hidden, width]
                or gate.get_dtype() not in formats
                or gate.get_dtype() != up.get_dtype() or gate.get_dtype() != down.get_dtype()):
            raise Unsupported("Expected matching floating gate, up and down matrices")
        start, end = _interval(width, rank, size)
        tensors = (gate[start:end, :], up[start:end, :], down[:, start:end])
        if scale_names is None:
            weights = tuple(t.to(device=device, dtype=torch.float32, copy=True).contiguous() for t in tensors)
        else:
            state, specs, offsets = {}, {}, {}
            first, last = start//block_size, (end+block_size-1)//block_size
            for i,(key,scale_key,t) in enumerate(zip(names,scale_names,tensors)):
                scale=checkpoint.get_slice(scale_key)
                shape=(hidden,width) if i==2 else (width,hidden)
                if (scale.get_dtype()!='F32' or
                        scale.get_shape()!=[(d+block_size-1)//block_size for d in shape]):
                    raise Unsupported("Scale grid must cover its full weight matrix")
                state[key]=t.contiguous()
                state[scale_key]=(scale[:,first:last] if i==2 else scale[first:last,:]).contiguous()
                specs[key]=(scale_key,'block',block_size)
                offsets[key]=(0,start%block_size) if i==2 else (start%block_size,0)
            decoded=load_scaled_weights(state,specs,device=device,block_offsets=offsets)
            weights=tuple(decoded[key] for key in names)
            record('sharding/block_fp8')
    return sig.digest(), (start, end), weights


def _read_many(path, layers, rank, size, device, *, scale_layers=None, block_size=128):
    """Bind ordered triples to immutable checkpoint files, hashed once per rank."""
    def triples(rows):
        if not isinstance(rows,(list,tuple)) or not rows:
            raise Unsupported("Expected a nonempty sequence of layer key triples")
        result=[]
        for row in rows:
            if (not isinstance(row,(list,tuple)) or len(row)!=3
                    or any(not isinstance(k,str) or not k or '\0' in k for k in row)):
                raise Unsupported("Expected three keys per layer")
            result.append(tuple(row))
        return result

    names=triples(layers)
    scales=triples(scale_layers) if scale_layers is not None else [None]*len(names)
    paths=path if isinstance(path,(list,tuple)) else [path]*len(names)
    if len(scales)!=len(names) or len(paths)!=len(names):
        raise Unsupported("Expected one checkpoint and scale triple per layer")
    files=[Path(p).resolve(strict=True) for p in paths]
    def identity():
        result={}
        for file in dict.fromkeys(files):
            st=file.stat()
            result[file]=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
        return result

    before=identity()
    digests={file:_digest(file) for file in before}
    seen=set()
    parts=[]
    for file,keys,scale in zip(files,names,scales):
        digest=digests[file]
        for key in keys+(scale or ()):
            entry=(digest.digest(),key)
            if entry in seen:
                raise Unsupported("Tied or duplicated shard keys are unsupported")
            seen.add(entry)
        parts.append(_read(file,keys,rank,size,device,digest=digest,
                           scale_names=scale,block_size=block_size))
    if identity()!=before:
        raise Unsupported("Checkpoint changed while loading shards")
    signature=hashlib.sha256(b''.join(part[0] for part in parts)).digest()
    return signature,parts


def _group():
    if not dist.is_available() or not dist.is_initialized() or dist.get_backend() != 'gloo':
        raise Unsupported("Initialize a Gloo group explicitly before loading a shard")
    rank,size=dist.get_rank(),dist.get_world_size()
    if size<2:
        raise Unsupported("Distributed inference requires multiple ranks")
    return rank,size,weakref.ref(dist.group.WORLD)


def _exchange(phase, ok, signature, size, rows=0):
    # Fixed-size messages let every rank reject a load/forward order mismatch
    # before attempting any differently sized data collective.
    data = torch.tensor([phase, int(ok), rows, *signature], device='cpu', dtype=torch.int64)
    received = [torch.empty_like(data) for _ in range(size)]
    dist.all_gather(received, data)
    replies = [x.tolist() for x in received]
    if any(row[0] != phase for row in replies):
        raise Unsupported("Ranks entered different collective phases")
    return [row[1:] for row in replies]


class GatedMLPShard:
    """A bias-free SiLU-gated projection split across the default Gloo group.

    All ranks must enter load and each forward in the same order. Rank zero
    supplies a 2D FP32 input. Every other rank passes None. The output is
    replicated on each rank's local device. Use a finite process-group timeout.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, path, names, device, *, scale_names=None, block_size=128):
        self.rank,self.size,self.group=_group()
        failure = None
        try:
            signature, self.interval, self.weights = _read(
                path, names, self.rank, self.size, device, scale_names=scale_names, block_size=block_size)
        except Exception as exc:
            failure = exc
            signature = bytes(32)
        records = _exchange(1, failure is None, signature, self.size)
        if any(not row[0] or row != records[0] for row in records):
            raise Unsupported("Shard load failed or ranks disagree on checkpoint and tensor names") from failure
        self._finish(signature)

    def _finish(self,signature):
        self.signature = signature
        self.device = self.weights[0].device
        self.hidden = self.weights[0].shape[1]
        record('sharding/gloo_load')

    @classmethod
    @torch.inference_mode(False)
    @torch.no_grad()
    def load_many(cls, path, layers, device, *, scale_layers=None, block_size=128):
        """Load an ordered sequence of gate/up/down key triples on all ranks.

        Pass one file or a path per triple. FP8 layers require corresponding
        scale triples in the same files. Check one fixed-size manifest
        before returning any layers. All ranks must agree on order and length.
        """
        rank,size,group=_group()
        failure=None
        try:
            signature,parts=_read_many(path,layers,rank,size,device,
                                       scale_layers=scale_layers,block_size=block_size)
        except Exception as exc:
            failure=exc
            signature=bytes(32)
        records=_exchange(4,failure is None,signature,size)
        if any(not row[0] or row!=records[0] for row in records):
            raise Unsupported("Ranks failed to load the same ordered set of layers") from failure
        result=[]
        for key,interval,weights in parts:
            shard=cls.__new__(cls)
            shard.rank,shard.size,shard.group=rank,size,group
            shard.interval,shard.weights=interval,weights
            shard._finish(key)
            result.append(shard)
        record('sharding/gloo_manifest')
        return tuple(result)

    @torch.inference_mode(False)
    @torch.no_grad()
    def __call__(self, x=None):
        if not dist.is_initialized() or self.group() is not dist.group.WORLD:
            raise Unsupported("The original Gloo group has ended")
        if self.rank == 0:
            good = (isinstance(x, torch.Tensor) and x.layout == torch.strided and x.ndim == 2
                    and x.size(1) == self.hidden and x.size(0) > 0 and x.dtype == torch.float32
                    and x.device == self.device and not x.requires_grad)
        else:
            good = x is None
        meta = _exchange(2, good, self.signature, self.size, x.size(0) if good and self.rank == 0 else 0)
        if not all(row[0] and row[2:] == meta[0][2:] for row in meta):
            raise Unsupported("Expected matching shards and one FP32 input on rank zero")
        shape = (meta[0][1], self.hidden)
        if self.rank == 0:
            data = x.detach().to('cpu', copy=True).contiguous()
        else:
            data = torch.empty(shape, dtype=torch.float32, device='cpu')
        dist.broadcast(data, src=0)
        failure = None
        try:
            local = data.to(self.device)
            gate, up, down = self.weights
            partial = F.linear(F.silu(F.linear(local, gate)) * F.linear(local, up), down).cpu()
        except Exception as exc:
            failure = exc
        if not all(row[0] for row in _exchange(3, failure is None, self.signature, self.size)):
            raise Unsupported("A rank failed before the output reduction") from failure
        dist.all_reduce(partial, op=dist.ReduceOp.SUM)
        result = partial.to(self.device)
        record('sharding/gloo_all_reduce')
        return result


def _route_table(parts,rank,group):
    if (type(parts) is not dict or not parts or len(parts)>65536
            or any(type(k) is not int or not 0<=k<2**31 for k in parts)):
        raise Unsupported("Expected a nonempty mapping of nonnegative expert IDs")
    table=dict(sorted(parts.items()))
    digest=hashlib.sha256()
    devices=set()
    for index,part in table.items():
        if (type(part) is not GatedMLPShard or part.rank!=rank or part.group() is not group
                or len(part.signature)!=32):
            raise Unsupported("Expected local shards bound to the same group")
        devices.add(part.device)
        digest.update(index.to_bytes(4,'little')+part.signature)
    if len(devices)!=1:
        raise Unsupported("Use one local device for the expert table")
    return table,digest.digest()


class RoutedMLPGroup:
    """Serial Gloo service for a variable sequence of calls selected on rank zero.

    All ranks create the table and enter run together. Supply a zero-argument
    callback only on rank zero. The callback can invoke group(index, input)
    in any order. Peers never need the selected IDs or token counts in advance.
    """
    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self,parts):
        self.rank,self.size,self.group=_group()
        error=None
        try:
            self._parts,self._signature=_route_table(parts,self.rank,self.group())
        except Exception as exc:
            self._signature=bytes(32)
            error=exc
        meta=_exchange(5,error is None,self._signature,self.size)
        if any(not m[0] or m!=meta[0] for m in meta):
            raise Unsupported("Routed expert manifests disagree") from error
        self._control=torch.empty(1,dtype=torch.int64,device='cpu')
        self._running=False
        self._failed=False

    @torch.inference_mode(False)
    @torch.no_grad()
    def _command(self,index):
        if not self.rank:
            self._control.fill_(index)
        dist.broadcast(self._control,src=0)
        return int(self._control.item())

    def __call__(self,index,x):
        if (not self._running or self.rank or self._failed or type(index) is not int
                or index not in self._parts):
            raise Unsupported("Expected a loaded expert in the active rank-zero callback")
        try:
            self._command(index)
            output=self._parts[index](x)
        except BaseException:
            # The peers also exit the failed collective. Do not send a second
            # termination broadcast into an already abandoned receive loop.
            self._failed=True
            raise
        record('sharding/routed')
        return output

    @torch.inference_mode(False)
    @torch.no_grad()
    def _begin(self,fn):
        if self._running or not dist.is_initialized() or self.group() is not dist.group.WORLD:
            raise Unsupported("Expected the original idle Gloo group")
        meta=_exchange(6,fn is None if self.rank else callable(fn),self._signature,self.size)
        if any(not m[0] or m!=meta[0] for m in meta):
            raise Unsupported("Expected the same route table and a callback only on rank zero")

    def run(self,fn=None):
        self._begin(fn)
        self._running=True
        self._failed=False
        try:
            if self.rank:
                while True:
                    index=self._command(None)
                    if index==-1:
                        return None
                    if index not in self._parts:
                        raise Unsupported("Controller aborted expert routing")
                    self._parts[index]()
                    record('sharding/routed')
            try:
                with torch.inference_mode():
                    result=fn()
                if self._failed:
                    raise Unsupported("A routed call failed inside the callback")
            except BaseException:
                if not self._failed:
                    self._command(-2)
                raise
            self._command(-1)
            return result
        finally:
            self._running=False


def _partition(keys,stages,size):
    """Assign each parameter to one rank, rejecting omissions and overlaps."""
    if type(stages) not in (list,tuple) or len(stages)!=size:
        raise Unsupported("Provide a complete key list per rank")
    seen=set()
    parts=[]
    for stage in stages:
        if (type(stage) not in (list,tuple) or not stage
                or any(type(key) is not str or not key or '\0' in key for key in stage)
                or len(set(stage))!=len(stage) or seen.intersection(stage)):
            raise Unsupported("Expected disjoint nonempty stage keys")
        seen.update(stage)
        parts.append(tuple(sorted(stage)))
    if seen!=set(keys):
        raise Unsupported("Every checkpoint entry must belong to exactly one stage")
    return tuple(parts)


def _read_stage(path,stages,rank,size,device,*,shard_hashes=None):
    from safetensors import safe_open
    path=Path(path)
    def identity():
        s=path.stat()
        return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns
    before=identity()
    digest=_digest(path)
    target=torch.device(device)
    if target.type not in ('cpu','mps') or target.index not in (None,0):
        raise Unsupported("Expected a CPU or MPS stage")
    with safe_open(str(path),framework='pt',device='cpu') as f:
        if shard_hashes is None:
            parts=_partition(f.keys(),stages,size)
        else:
            if (type(shard_hashes) not in (list,tuple) or len(shard_hashes)!=size
                    or any(type(s) is not str or len(s)!=64 or any(c not in '0123456789abcdef' for c in s)
                           for s in shard_hashes) or shard_hashes[rank]!=digest.hexdigest()):
                raise Unsupported("Expected a verified checkpoint digest for every stage")
            # The manifest is global, but each process opens only its own file.
            keys=(key for stage in stages for key in stage)
            parts=_partition(keys,stages,size)
            if set(f.keys())!=set(parts[rank]):
                raise Unsupported("Local shard keys must match exactly one pipeline stage")
            digest=hashlib.sha256(b'metalport-stage-files\0')
            for sha in shard_hashes:
                digest.update(bytes.fromhex(sha))
        digest.update(b'\0\0'.join('\0'.join(stage).encode() for stage in parts))
        state={}
        for key in parts[rank]:
            if f.get_slice(key).get_dtype() not in ('F32','F16','BF16'):
                raise Unsupported("Expected a floating-point checkpoint")
            state[key]=f.get_tensor(key).to(device=target,dtype=torch.float32,copy=True)
    if before!=identity():
        raise Unsupported("Checkpoint changed during stage load")
    return digest.digest(),state


class PipelineStage:
    """One exclusive checkpoint partition and a serial, shape-preserving Gloo stage.

    Each rank runs its own function once. Input comes from rank zero. The final
    hidden state is available to every rank. Supply an explicit process-group
    timeout and discard model state after errors, since callbacks can mutate KV.
    With shard_hashes, path denotes only the local stage file. Supply identical
    rank-ordered SHA-256 digests and complete key partitions on all ranks.
    """
    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self,path,stages,device,*,shard_hashes=None):
        self.rank,self.size,self.group=_group()
        error=None
        try:
            self.signature,self.state=_read_stage(path,stages,self.rank,self.size,device,
                                                  shard_hashes=shard_hashes)
        except Exception as exc:
            self.signature=bytes(32)
            error=exc
        replies=_exchange(7,error is None,self.signature,self.size)
        if any(not r[0] or r!=replies[0] for r in replies):
            raise Unsupported("Pipeline partitions disagree or failed to load") from error
        self.device=next(iter(self.state.values())).device
        self._failed=False
        self._step=0
        record('sharding/pipeline_load')

    @torch.inference_mode(False)
    @torch.no_grad()
    def run(self,fn,x=None):
        if self._failed or not dist.is_initialized() or self.group() is not dist.group.WORLD:
            raise Unsupported("Expected a healthy original Gloo group")
        self._failed=True
        try:
            result=self._forward(fn,x)
        except Unsupported:
            raise
        except RuntimeError as exc:
            raise Unsupported("Gloo pipeline transfer failed") from exc
        self._step+=1
        self._failed=False
        record('sharding/pipeline_step')
        return result

    def _forward(self,fn,x):
        def valid(t):
            return (isinstance(t,torch.Tensor) and t.layout==torch.strided and t.ndim==3
                    and t.device==self.device and t.dtype==torch.float32 and not t.requires_grad
                    and 0<t.numel()<=2**26)
        ticket=hashlib.sha256(self.signature+self._step.to_bytes(8,'little')).digest()
        good=callable(fn) and (x is None if self.rank else valid(x))
        replies=_exchange(8,good,ticket,self.size)
        if any(not r[0] or r!=replies[0] for r in replies):
            raise Unsupported("Expected matching stages and rank-zero [batch,time,hidden] input")
        shape=(torch.empty(3,dtype=torch.int64,device='cpu') if self.rank
               else torch.tensor(list(x.shape),dtype=torch.int64,device='cpu'))
        dist.broadcast(shape,src=0)
        dims=tuple(shape.tolist())
        if min(dims)<=0 or dims[0]*dims[1]*dims[2]>2**26:
            raise Unsupported("Invalid pipeline shape")
        for src in range(self.size):
            error=None
            try:
                if self.rank==src:
                    with torch.inference_mode():
                        value=fn(x)
                    if not valid(value) or value.shape!=dims:
                        raise Unsupported("Expected a local FP32 result with the same shape")
                    data=value.to(device='cpu',copy=True).contiguous()
                else:
                    data=torch.empty(dims,dtype=torch.float32,device='cpu')
            except Exception as exc:
                error=exc
            replies=_exchange(9,error is None,ticket,self.size,src)
            if any(not r[0] or r!=replies[0] for r in replies):
                raise Unsupported("Pipeline stage failed before send") from error
            dist.broadcast(data,src=src)
            x=data.to(self.device) if self.rank==src+1 or src==self.size-1 else None
        return x
