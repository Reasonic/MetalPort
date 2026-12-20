"""Inference adapter for fixed-shape callable capture."""

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

from .graph_dynamic import DynamicGraph
from .graph_buffers import binding_signature
from .graph_ops import require


class _Call(torch.nn.Module):
    def __init__(self, fn, spec):
        super().__init__()
        self.fn = fn
        self.spec = spec
        self.training = False

    def forward(self, *tensors):
        return self.fn(*tree_unflatten(list(tensors), self.spec))


def _hooks(fn):
    # Pure nested transforms, such as output collectors, participate
    # in export. Replacing such a hook changes the captured computation.
    if not isinstance(fn, torch.nn.Module):
        return ()
    return tuple(
        (id(layer), kind, key, id(hook))
        for layer in fn.modules()
        for kind in ("_forward_pre_hooks", "_forward_hooks")
        for key, hook in getattr(layer, kind).items()
    )


def _compile(fn, sample, warmup):
    flat, spec = tree_flatten(sample)
    require(
        flat and all(type(x) is torch.Tensor for x in flat),
        "Expected positional inputs with only tensor leaves",
    )
    bindings = binding_signature(fn)
    graph = DynamicGraph(_Call(fn, spec), tuple(flat), tuple({} for _ in flat), False)
    require(binding_signature(fn) == bindings, "Module storage changed during capture")
    hooks = _hooks(fn)
    for _ in range(warmup):
        graph.replay(*flat)

    def run(*args):
        require(not torch.is_grad_enabled(), "Graphed callables support inference only")
        values, layout = tree_flatten(args)
        require(layout == spec, "Callable input structure changed")
        require(_hooks(fn) == hooks, "Graphed module hooks changed")
        require(binding_signature(fn) == bindings, "Graphed module storage changed")
        with torch.inference_mode():
            return graph.replay(*values)

    return run


def make_graphed_callables(
    callables, sample_args, num_warmup_iters=3, allow_unused_input=False, pool=None
):
    """Compile fixed tensor pytrees as guarded inference graphs.

    Only install forwards after all exports and warmups have succeeded.
    The inference path does not implement autograd or allocator pools.
    """
    require(not torch.is_grad_enabled(), "Use no_grad or inference_mode")
    require(pool is None, "Shared CUDA allocator pools are unsupported for callables")
    require(
        type(num_warmup_iters) is int
        and num_warmup_iters >= 0
        and type(allow_unused_input) is bool,
        "Invalid graphed callable options",
    )
    single = not isinstance(callables, tuple)
    functions = (callables,) if single else callables
    samples = (sample_args,) if single else sample_args
    require(
        functions
        and type(samples) is tuple
        and len(functions) == len(samples)
        and all(
            callable(fn) and type(sample) is tuple
            for fn, sample in zip(functions, samples)
        ),
        "Pass matching callables and positional sample tuples",
    )
    modules = set()
    for fn in functions:
        if isinstance(fn, torch.nn.Module):
            require(
                not (fn._forward_hooks or fn._forward_pre_hooks),
                "Capture before attaching top-level hooks",
            )
            for layer in fn.modules():
                require(id(layer) not in modules, "Overlapping module captures")
                require(not layer._backward_hooks, "Backward hooks require autograd")
                modules.add(id(layer))
    with torch.inference_mode():
        compiled = [
            _compile(fn, sample, num_warmup_iters)
            for fn, sample in zip(functions, samples)
        ]
    results = []
    for fn, run in zip(functions, compiled):
        if isinstance(fn, torch.nn.Module):
            fn.forward = run
            results.append(fn)
        else:
            results.append(run)
    return results[0] if single else tuple(results)
