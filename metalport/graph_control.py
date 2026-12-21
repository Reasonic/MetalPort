"""Import fixed Torch export conditionals into the native MPSGraph recorder."""

import operator

import torch

from .graph import capture_in_pool, cond
from .graph_dynamic import _export
from .graph_ops import require
from .runtime import Unsupported


def _program(module, args):
    exported = _export(module, args, tuple({} for _ in args), False)

    for sub in exported.graph_module.modules():
        if not isinstance(sub, torch.fx.GraphModule):
            continue
        for node in sub.graph.nodes:
            if node.op in ("placeholder", "get_attr", "output"):
                continue
            schema = getattr(node.target, "_schema", None)
            require(
                node.op == "call_function"
                and (
                    node.target is torch.ops.higher_order.cond
                    or node.target is operator.getitem
                    or schema is not None
                    and schema.name.startswith("aten::")
                    and not schema.is_mutable
                ),
                f"Expected pure tensor operations in a fixed conditional, got {node.target}",
            )
    return exported.module()


class _Control(torch.fx.Interpreter):
    def call_function(self, target, args, kwargs):
        if target is torch.ops.higher_order.cond:
            predicate, yes, no, operands = args
            require(
                not kwargs
                and all(isinstance(x, torch.fx.GraphModule) for x in (yes, no))
            )

            def branch(module):
                def trace(*inputs):
                    values = _Control(module).run(*inputs)
                    require(
                        isinstance(values, (tuple, list)) and len(values) > 0,
                        "Expected tensor outputs per conditional",
                    )
                    return tuple(values)

                return trace

            return cond(predicate, branch(yes), branch(no), tuple(operands))
        require(
            not isinstance(target, torch._ops.HigherOrderOperator),
            "Unsupported higher-order operator in fixed control graph",
        )
        return super().call_function(target, args, kwargs)


def capture_control(module, args, *, pool=None):
    """Capture a fixed eval module using torch.cond without editing its forward.

    Inputs and weights stay bound to their original MPS allocations. Each
    branch returns fresh tensors. For changing shapes use capture_dynamic.
    """
    require(
        torch.is_inference_mode_enabled()
        and isinstance(module, torch.nn.Module)
        and all(not m.training for m in module.modules()),
        "Use an eval module in inference mode",
    )
    require(
        isinstance(args, tuple)
        and args
        and all(type(x) is torch.Tensor and x.is_mps for x in args),
        "Pass a tuple of fixed MPS tensors",
    )
    try:
        program = _program(module, args)
        require(
            any(n.target is torch.ops.higher_order.cond for n in program.graph.nodes),
            "Expected a tensor conditional",
        )
        return capture_in_pool(pool, "mpsgraph", _Control(program).run, *args)
    except Unsupported:
        raise
    except Exception as exc:
        raise Unsupported(f"Cannot capture a fixed conditional: {exc}") from exc


def capture_choice(predicate, left, right, args, *, pool=None):
    """Join two fixed eval modules when nested torch.cond export is unavailable.

    Export each arm independently so Python inspection in one module cannot
    interfere with tracing an equivalent module in the other branch.
    """
    require(
        torch.is_inference_mode_enabled()
        and isinstance(args, tuple)
        and args
        and all(type(x) is torch.Tensor and x.is_mps for x in args)
        and all(
            isinstance(m, torch.nn.Module) and not any(s.training for s in m.modules())
            for m in (left, right)
        ),
        "Use eval modules, MPS tensors and inference mode",
    )
    try:
        programs = [_program(m, args) for m in (left, right)]
        state = tuple(
            t for module in programs for t in (*module.parameters(), *module.buffers())
        )

        def arm(program):
            def trace(*operands):
                return _Control(program).run(*operands[: len(args)])

            return trace

        return capture_in_pool(
            pool,
            "mpsgraph",
            cond,
            predicate,
            arm(programs[0]),
            arm(programs[1]),
            args + state,
        )
    except Unsupported:
        raise
    except Exception as exc:
        raise Unsupported(f"Cannot capture fixed choices: {exc}") from exc
