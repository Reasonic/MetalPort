"""Lift explicitly named in-place module buffers into guarded graph inputs."""

import torch

from .graph_ops import require


def binding_signature(fn):
    if not isinstance(fn, torch.nn.Module):
        return ()
    require(all(not layer.training for layer in fn.modules()), "Expected eval modules")
    return tuple(
        (name, id(x), x.data_ptr(), x.device, x.dtype, tuple(x.shape), x.stride())
        for name, x in (
            *fn.named_parameters(remove_duplicate=False),
            *fn.named_buffers(remove_duplicate=False),
        )
    )


class _Lifted(torch.nn.Module):
    def __init__(self, module, names):
        super().__init__()
        self.model = module
        self.names = names
        self.training = False

    def forward(self, *args):
        count = len(self.names)
        values = args[-count:]
        mapping = dict(zip(self.names, values))
        result = torch.func.functional_call(
            self.model, mapping, args[:-count], tie_weights=False
        )
        # A Python rebind is different from writing through the argument.
        require(
            all(mapping[name] is x for name, x in zip(self.names, values)),
            "Captured buffers require in-place updates",
        )
        return result


class BoundBuffers:
    def __init__(self, module, names):
        self.module = module
        self.names = names
        buffers = dict(module.named_buffers(remove_duplicate=False))
        require(
            all(type(name) is str and name in buffers for name in names)
            and len(set(names)) == len(names),
            "Expected distinct registered buffer names",
        )
        self.values = tuple(buffers[name] for name in names)
        require(
            all(
                type(t) is torch.Tensor
                and t.is_mps
                and not t.requires_grad
                and t.is_contiguous()
                and t.storage_offset() == 0
                and t.numel() > 0
                for t in self.values
            ),
            "Expected contiguous MPS inference buffers",
        )
        self.pointers = tuple(t.untyped_storage().data_ptr() for t in self.values)
        require(len(set(self.pointers)) == len(names), "Aliased mutable buffers")
        self.bindings = binding_signature(module)

    def check(self):
        require(
            binding_signature(self.module) == self.bindings,
            "Module storage or state bindings changed",
        )
        buffers = dict(self.module.named_buffers(remove_duplicate=False))
        require(
            all(
                buffers.get(name) is t and t.untyped_storage().data_ptr() == ptr
                for name, t, ptr in zip(self.names, self.values, self.pointers)
            ),
            "Captured module buffer was replaced",
        )
        protected = tuple(self.module.parameters()) + tuple(
            t for name, t in buffers.items() if name not in self.names
        )
        require(
            all(
                not t.is_mps or t.untyped_storage().data_ptr() not in self.pointers
                for t in protected
            ),
            "Mutable buffer aliases protected module state",
        )
        return protected

    def lift(self):
        return _Lifted(self.module, self.names)
