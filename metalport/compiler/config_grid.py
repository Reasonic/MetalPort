"""Expand a finite, side-effect-free Triton configuration factory."""

import ast
from copy import deepcopy
from itertools import product
from math import prod
from .ir import require


def expand(source, decorator, settings):
    """Resolve local config grids, given explicit imported platform constants."""
    require(
        type(settings) is dict
        and all(
            type(k) is str and (type(v) is bool or type(v) is dict and not v)
            for k, v in settings.items()
        ),
        "Expected boolean platform flags or empty tuning options",
    )
    tree = ast.parse(source)
    imports = {
        a.asname or a.name
        for n in tree.body
        if isinstance(n, ast.ImportFrom)
        for a in n.names
    }
    require(
        settings.keys() <= imports
        and not any(
            isinstance(n, ast.Name)
            and isinstance(n.ctx, ast.Store)
            and n.id in settings
            for n in ast.walk(tree)
        ),
        "Only imported constants may be specified",
    )
    result = deepcopy(decorator)
    for kw in result.keywords[:]:
        if kw.arg is None:
            require(
                isinstance(kw.value, ast.Name) and settings.get(kw.value.id) == {},
                "Unknown autotune keyword mapping",
            )
            result.keywords.remove(kw)
    calls = [k for k in result.keywords if k.arg == "configs"]
    require(len(calls) == 1)
    call = calls[0].value
    if not isinstance(call, ast.Call):
        return result
    require(isinstance(call.func, ast.Name) and not call.args and not call.keywords)
    functions = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == call.func.id
    ]
    require(len(functions) == 1)
    fn = functions[0]
    require(
        not fn.decorator_list
        and not fn.args.args
        and not fn.args.kwonlyargs
        and not fn.args.posonlyargs
        and not fn.args.vararg
        and not fn.args.kwarg
    )
    values = {}

    def collect(body):
        for n in body:
            if (
                isinstance(n, ast.Expr)
                and isinstance(n.value, ast.Constant)
                and type(n.value.value) is str
            ):
                continue
            if isinstance(n, ast.If):
                require(
                    isinstance(n.test, ast.Name)
                    and type(settings.get(n.test.id)) is bool,
                    "Unknown platform condition",
                )
                collect(n.body if settings[n.test.id] else n.orelse)
                continue
            require(
                isinstance(n, ast.Assign)
                and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name)
                and isinstance(n.value, (ast.List, ast.Tuple))
                and 0 < len(n.value.elts) <= 32
            )
            require(
                all(
                    isinstance(v, ast.Constant)
                    and type(v.value) is int
                    and 1 <= v.value <= 65536
                    for v in n.value.elts
                )
            )
            values[n.targets[0].id] = n.value.elts

    collect(fn.body[:-1])
    last = fn.body[-1]
    require(isinstance(last, ast.Return) and isinstance(last.value, ast.ListComp))
    grid = last.value
    axes = {}
    for generator in grid.generators:
        require(
            not generator.ifs
            and not generator.is_async
            and isinstance(generator.target, ast.Name)
            and generator.target.id not in axes
            and isinstance(generator.iter, ast.Name)
            and generator.iter.id in values
        )
        axes[generator.target.id] = values[generator.iter.id]
    require(
        1 <= len(axes) <= 4 and prod(map(len, axes.values())) <= 64,
        "Excessive tuning grid",
    )

    class Substitute(ast.NodeTransformer):
        def visit_Name(self, node):
            return self.bindings.get(node.id, node)

    substitute = Substitute()
    items = []
    for vals in product(*axes.values()):
        substitute.bindings = dict(zip(axes, vals))
        items.append(substitute.visit(deepcopy(grid.elt)))
    calls[0].value = ast.List(elts=items, ctx=ast.Load())
    return result
