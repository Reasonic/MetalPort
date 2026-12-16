"""Explicit whole-expert ownership for Gloo inference with a rank-zero router."""
import hashlib
import json
from pathlib import Path
import re

import torch
import torch.distributed as dist
from torch.nn import functional as F

from .runtime import Unsupported, record
from .sharding import RoutedMLPGroup, _digest, _exchange, _group, _read


def _manifest(owners, paths, rank, size, names, scales, block, hidden):
    """All ranks hash the same logical table, but supply only their own files."""
    if (type(owners) is not dict or not 1 <= len(owners) <= 65536 or type(paths) is not dict
            or any(type(k) is not int or not 0 <= k < 2**31 for k in (*owners, *paths))
            or type(hidden) is not int or not 0 < hidden < 2**31
            or type(block) is not int or block <= 0):
        raise Unsupported("Expected an expert ownership table and local checkpoint paths")
    for value in owners.values():
        if (type(value) not in (tuple, list) or len(value) != 2
                or type(value[0]) is not int or not 0 <= value[0] < size
                or type(value[1]) is not str or not re.fullmatch('[0-9a-f]{64}', value[1])):
            raise Unsupported("Expected an owner rank and SHA-256 per expert")
    if set(paths) != {i for i, (owner, _) in owners.items() if owner == rank}:
        raise Unsupported("Supply exactly the files owned by this rank")
    for keys in (names,) if scales is None else (names, scales):
        if (type(keys) not in (list, tuple) or len(keys) != 3
                or any(type(k) is not str or not k or '\0' in k for k in keys)):
            raise Unsupported("Expected three tensor names per weight or scale group")
    keys = list(names) + list(scales or ())
    if len(set(keys)) != len(keys):
        raise Unsupported("Weight and scale keys must be distinct")
    data = (sorted(owners.items()), names, scales, block, hidden)
    return hashlib.sha256(json.dumps(data, separators=(',', ':')).encode()).digest()


def _load(path, expected, names, scales, block, hidden, device, *, packed=False):
    path = Path(path).resolve(strict=True)

    def identity():
        s = path.stat()
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    before = identity()
    digest = _digest(path)
    if digest.hexdigest() != expected:
        raise Unsupported("Expert digest mismatch")
    if packed:
        from .packed_linear import PackedGatedMLP
        weights = PackedGatedMLP(path, names, scales, hidden, device)
        if identity() != before:
            raise Unsupported("Expert changed during load")
        return weights
    _, _, weights = _read(path, names, 0, 1, device, scale_names=scales, block_size=block, digest=digest)
    if identity() != before or weights[0].shape[1] != hidden:
        raise Unsupported("Expert changed while loading or has the wrong hidden width")
    return weights


class _Expert:
    def __init__(self, owner, weights, hidden, rank, size, device, signature):
        self.owner, self.weights, self.hidden = owner, weights, hidden
        self.rank, self.size, self.device = rank, size, device
        self.signature = signature

    def project(self, x):
        if isinstance(self.weights, tuple):
            gate, up, down = self.weights
            y = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)
        else:
            y = self.weights(x)
        record('sharding/expert_compute')
        return y

    @torch.inference_mode(False)
    @torch.no_grad()
    def __call__(self, x=None):
        # The small control messages are collective. Only the selected
        # worker and the controller transfer activation tensors.
        valid = (x is None if self.rank else isinstance(x, torch.Tensor) and x.ndim == 2
                 and x.layout == torch.strided and x.dtype == torch.float32 and x.device == self.device
                 and not x.requires_grad and x.size(1) == self.hidden and 0 < x.numel() < 2**31)
        replies = _exchange(10, valid, self.signature, self.size,
                            x.size(0) if valid and not self.rank else 0)
        if any(not r[0] or r[2:] != replies[0][2:] for r in replies):
            raise Unsupported("Expected an agreed expert and a single FP32 input on rank zero")
        shape = (replies[0][1], self.hidden)
        failure = None
        try:
            if self.owner and self.rank == 0:
                data = x.detach().to('cpu', copy=True).contiguous()
            elif self.owner and self.rank == self.owner:
                data = torch.empty(shape, device='cpu', dtype=torch.float32)
        except Exception as exc:
            failure = exc
        if not all(r[0] for r in _exchange(11, failure is None, self.signature, self.size)):
            raise Unsupported("Could not stage expert input") from failure
        if self.owner:
            if self.rank == 0:
                dist.send(data, dst=self.owner)
            elif self.rank == self.owner:
                dist.recv(data, src=0)
        if self.rank == self.owner:
            try:
                result = self.project(data.to(self.device) if self.owner else x)
                if self.owner:
                    result = result.cpu().contiguous()
            except Exception as exc:
                failure = exc
        if not all(r[0] for r in _exchange(12, failure is None, self.signature, self.size)):
            raise Unsupported("Expert owner failed before returning the output") from failure
        if self.owner:
            if self.rank == self.owner:
                dist.send(result, dst=0)
            elif self.rank == 0:
                dist.recv(data, src=self.owner)
                try:
                    result = data.to(self.device)
                    record('sharding/expert_transfer')
                except Exception as exc:
                    failure = exc
            # Do not let peers re-enter the command broadcast if the final
            # device copy failed after the owner sent its output.
            if not all(r[0] for r in _exchange(14, failure is None, self.signature, self.size)):
                raise Unsupported("Could not return the expert output") from failure
        return result if self.rank == 0 else None


class ExpertParallelGroup(RoutedMLPGroup):
    """Keep complete experts on single ranks, including block-scaled FP8 weights.

    Provide the same {index: (rank, file_sha256)} table on all ranks. The
    local path dictionary contains only files assigned to this rank. Call
    run(callback) on rank zero and run() elsewhere, with a finite Gloo timeout.
    """
    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, owners, paths, names, hidden, device, *, scale_names=None, block_size=128,
                 packed=False):
        self.rank, self.size, self.group = _group()
        self._parts = {}
        failure = None
        try:
            self._signature = _manifest(owners, paths, self.rank, self.size, names,
                                        scale_names, block_size, hidden)
            target = torch.device(device)
            if target.type not in ('cpu', 'mps') or target.index not in (None, 0):
                raise Unsupported("Expected CPU or MPS")
            if type(packed) is not bool or (packed and (target.type != 'mps' or scale_names is None
                                                       or block_size != 128)):
                raise Unsupported("Packed experts require block-128 scales and MPS")
            target = torch.empty(0, device=target).device
            for idx, (owner, sha) in sorted(owners.items()):
                weights = None
                if self.rank == owner:
                    weights = _load(paths[idx], sha, names, scale_names, block_size, hidden, target, packed=packed)
                    record('sharding/expert_load')
                sig = hashlib.sha256(self._signature + idx.to_bytes(4, 'little')).digest()
                self._parts[idx] = _Expert(owner, weights, hidden, self.rank, self.size, target, sig)
        except Exception as exc:
            self._signature = bytes(32)
            failure = exc
        replies = _exchange(13, failure is None, self._signature, self.size)
        if any(not r[0] or r != replies[0] for r in replies):
            raise Unsupported("Expert loading failed or owners disagree") from failure
        self._control = torch.empty(1, dtype=torch.int64, device='cpu')
        self._running = self._failed = self._lost = False

    def __call__(self, index, x):
        # A controller-owned expert needs no activation transfer or wake-up.
        # Peers stay inside the command broadcast until the next remote call.
        if self._running and not self.rank and not self._failed and type(index) is int:
            part = self._parts.get(index)
            if part is not None and not part.owner:
                if not (isinstance(x, torch.Tensor) and x.ndim == 2 and x.layout == torch.strided
                        and x.dtype == torch.float32 and x.device == part.device and not x.requires_grad
                        and x.size(1) == part.hidden and 0 < x.numel() < 2**31):
                    raise Unsupported("Expected a local FP32 matrix with the declared hidden width")
                result = part.project(x)
                record('sharding/routed')
                return result
        return super().__call__(index, x)

    def run(self, fn=None):
        if self._lost:
            raise Unsupported("Rebuild the group after a communication failure")
        callback_error = None

        def invoke():
            nonlocal callback_error
            try:
                return fn()
            except RuntimeError as exc:
                if not self._failed:
                    callback_error = exc
                raise

        try:
            return super().run(invoke if not self.rank and callable(fn) else fn)
        except Unsupported:
            raise
        except RuntimeError as exc:
            if exc is callback_error:
                raise
            self._lost = True
            raise Unsupported("Expert execution interrupted, rebuild the group") from exc
