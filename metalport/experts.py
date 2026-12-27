"""Opt-in demand loading for serial inference through indexed expert lists."""
from collections import OrderedDict
from collections.abc import Mapping
from copy import deepcopy
from functools import partial

import torch
from torch import nn

from .diffusion import load_block
from .packed_linear import PackedGatedMLP
from .runtime import Unsupported, record


class ExpertBank(nn.Module):
    """Indexable inference calls backed by a bounded LRU of materialized experts.

    read(index) returns a complete CPU state mapping for that expert, including
    declared scales. The reader and checkpoint must stay fixed for this bank's
    lifetime. Use one bank per serial worker. Only stateless experts are valid.
    For sharded lists, local_indices declares exactly the non-None slots.
    Reads use global expert IDs. Nonlocal calls fail before touching the cache.
    packed_swiglu explicitly replaces expert.forward with down(silu(gate(x))*up(x)).
    Declare the three weight keys in gate, up, down order only for this exact math.
    With packed_swiglu, reuse_fp8 shares decoded weights across routed tokens.
    """

    def __init__(self, experts, read, *, capacity, device, dtype, fp8_specs=None,
                 packed_swiglu=None, local_indices=None, reuse_fp8=False):
        super().__init__()
        if (not isinstance(experts, nn.ModuleList) or type(capacity) is not int
                or not 1 <= capacity <= len(experts) or not callable(read)):
            raise Unsupported("Expected indexed experts, a reader and a valid cache capacity")
        target = torch.device(device)
        if (target.type not in ('cpu', 'mps') or target.index not in (None, 0)
                or dtype not in (torch.float32, torch.float16, torch.bfloat16)):
            raise Unsupported("Expected a CPU or MPS floating point target")
        if local_indices is None:
            local_indices = tuple(range(len(experts)))
        if (type(local_indices) is not tuple or any(type(i) is not int for i in local_indices)
                or capacity > len(local_indices)
                or local_indices != tuple(i for i, e in enumerate(experts) if e is not None)):
            raise Unsupported("Declare exactly the populated global expert indices in increasing order")
        if (any(m.training for m in experts.modules())
                or any(True for _ in experts.buffers())
                or any(not p.is_meta or not p.is_floating_point() for p in experts.parameters())):
            raise Unsupported("Use eval experts with meta parameters and no buffers")
        if fp8_specs is None:
            fp8_specs = {}
        if not isinstance(fp8_specs, dict):
            raise Unsupported("Expected a mapping of FP8 specifications")
        self._specs = dict(fp8_specs)
        scales = set()
        for spec in self._specs.values():
            if (not isinstance(spec, tuple) or len(spec) != 3 or not isinstance(spec[0], str)
                    or not spec[0]):
                raise Unsupported("Expected a separate scale name, layout and tile size")
            scales.add(spec[0])
        self._packed = packed_swiglu
        if type(reuse_fp8) is not bool or (reuse_fp8 and packed_swiglu is None):
            raise Unsupported("FP8 reuse requires a packed SwiGLU bank")
        self._reuse_fp8 = reuse_fp8
        if packed_swiglu is not None:
            if (target.type != 'mps' or dtype != torch.float32
                    or not isinstance(packed_swiglu, tuple) or len(packed_swiglu) != 3
                    or not all(isinstance(k, str) for k in packed_swiglu)
                    or set(packed_swiglu) != self._specs.keys() or len(scales) != 3
                    or any(spec[1:] != ('block', 128) for spec in self._specs.values())):
                raise Unsupported("Expected three distinct block-128 SwiGLU weights and scales on FP32 MPS")
        self._fields = []
        for expert in experts:
            if expert is None:
                self._fields.append(None)
                continue
            keys = set(expert.state_dict())
            if not keys or self._specs.keys() - keys or keys & scales:
                raise Unsupported("Expert states must include every declared projection")
            if packed_swiglu is not None:
                if keys != self._specs.keys():
                    raise Unsupported("Packed SwiGLU replaces exactly three bias-free projections")
                state = expert.state_dict()
                gate, up, down = (state[k].shape for k in packed_swiglu)
                if (len(gate) != 2 or gate != up or down != gate[::-1]
                        or any(n <= 0 or n % 128 for n in gate)):
                    raise Unsupported("Incompatible packed SwiGLU dimensions")
            self._fields.append(keys | scales)
        # Keep meta templates and transient weights out of module traversal.
        self._templates = tuple(experts)
        self._read = read
        self._capacity = capacity
        self._device = target.type
        self._dtype = dtype
        self._cache = OrderedDict()
        self.hits = self.misses = self.evictions = self.peak = 0
        self.eval()

    def __len__(self):
        return len(self._templates)

    def __getitem__(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError(index)
        if self._templates[index] is None:
            raise Unsupported("Requested a nonlocal expert")
        # A saved callable must look up its weights again after eviction.
        return partial(self, index)

    @property
    def resident(self):
        return tuple(self._cache)

    @property
    def resident_bytes(self):
        if self._packed is not None:
            return sum(expert.nbytes for expert in self._cache.values())
        return sum(p.numel() * p.element_size()
                   for expert in self._cache.values() for p in expert.parameters())

    def clear(self):
        self._cache.clear()

    def train(self, mode=True):
        if mode is not False:
            raise Unsupported("Demand-loaded experts are inference only")
        return super().train(False)

    def _apply(self, *args, **kwargs):
        raise Unsupported("Rebuild the expert bank to change placement or precision")

    def _save_to_state_dict(self, *args, **kwargs):
        raise Unsupported("A demand-loaded bank is not a complete checkpoint")

    def _load_from_state_dict(self, *args, **kwargs):
        raise Unsupported("Rebuild the bank with a new checkpoint reader")

    def _load(self, index):
        try:
            state = self._read(index)
        except (KeyError, FileNotFoundError) as exc:
            raise Unsupported(f"Missing checkpoint for expert {index}") from exc
        if (not isinstance(state, Mapping) or set(state) != self._fields[index]
                or any(not isinstance(t, torch.Tensor) or not t.is_cpu for t in state.values())):
            raise Unsupported(f"Expected the complete CPU state for expert {index}")
        if self._packed is not None:
            template = self._templates[index].state_dict()
            if any(state[key].shape != template[key].shape for key in self._packed):
                raise Unsupported("Packed expert shape differs from the meta template")
            return PackedGatedMLP._from_bank(state, self._packed, self._specs, self._device)
        return load_block(self._templates[index], state.__getitem__, '', self._device,
                          self._dtype, fp8_specs=self._specs)

    def forward(self, index, x):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError(index)
        if self._templates[index] is None:
            raise Unsupported("Requested a nonlocal expert")
        if (torch.is_grad_enabled() or self.training or not isinstance(x, torch.Tensor)
                or x.device.type != self._device or x.dtype != self._dtype):
            raise Unsupported("Use inference and the configured expert placement and dtype")
        if index in self._cache:
            self._cache.move_to_end(index)
            self.hits += 1
            record("expert_cache/hit")
        else:
            self.misses += 1
            if len(self._cache) == self._capacity:
                self._cache.popitem(last=False)
                self.evictions += 1
            self._cache[index] = self._load(index)
            self.peak = max(self.peak, len(self._cache))
            record("expert_cache/load")
        try:
            expert = self._cache[index]
            out = expert(x, reuse=True) if self._reuse_fp8 else expert(x)
            if not isinstance(out, torch.Tensor) or out.device != x.device or out.dtype != x.dtype:
                raise Unsupported("Expected an expert tensor on the input device and dtype")
            return out
        except Exception:
            self._cache.pop(index, None)
            raise


def load_expert_block(template, get_tensor, prefix, device, dtype, *, path, read_expert,
                      capacity, expert_specs=None, fp8_specs=None, zero_buffers=(),
                      packed_swiglu=None, local_indices=None, reuse_fp8=False):
    """Load a meta block, deferring only the named ModuleList to read_expert(index).

    The ordinary tensor reader, FP8 specs and zero buffers describe the eager
    part of the block. Expert keys and expert_specs are local to one expert.
    """
    if not isinstance(path, str) or not path:
        raise Unsupported("Expected a nonempty expert list path")
    if template.training or torch.is_grad_enabled() or any(not p.is_meta for p in template.parameters()):
        raise Unsupported("Expected an eval meta template and inference mode")
    block = deepcopy(template)
    parent, _, name = path.rpartition('.')
    owner = block.get_submodule(parent)
    bank = ExpertBank(owner.get_submodule(name), read_expert, capacity=capacity,
                      device=device, dtype=dtype, fp8_specs=expert_specs,
                      packed_swiglu=packed_swiglu, local_indices=local_indices,
                      reuse_fp8=reuse_fp8)
    setattr(owner, name, nn.ModuleList().eval())
    block = load_block(block, get_tensor, prefix, device, dtype, fp8_specs=fp8_specs,
                       zero_buffers=zero_buffers)
    setattr(block.get_submodule(parent), name, bank)
    return block
