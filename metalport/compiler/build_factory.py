"""Read a bounded CUDAExtension factory without importing the build script."""

import ast
import inspect
from .ir import require
from ..runtime import Unsupported


def guarded_body(tree):
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.If)
            and ast.unparse(stmt.test) == "__name__ == '__main__'"
        ):
            yield from stmt.body
        else:
            yield stmt


def factory(tree, call, requested):
    """Interpret local data operations on literal build arguments only."""
    if not isinstance(call.func, ast.Name):
        return
    if not any(
        isinstance(n, ast.Constant)
        and n.value in (requested, requested.rsplit(".", 1)[-1])
        for n in ast.walk(call)
    ):
        return
    choices = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == call.func.id
    ]
    if not choices:
        return
    require(len(choices) == 1, "Ambiguous build helper")
    fn = choices[0]
    a = fn.args
    require(
        not fn.decorator_list
        and not (a.posonlyargs or a.vararg or a.kwarg or a.kwonlyargs)
        and len(a.args) <= 24
        and not any(k.arg is None for k in call.keywords),
        "Unsupported build signature",
    )
    try:
        defaults = [inspect.Parameter.empty] * (len(a.args) - len(a.defaults)) + [
            literal(v) for v in a.defaults
        ]
        sig = inspect.Signature(
            inspect.Parameter(p.arg, inspect.Parameter.POSITIONAL_OR_KEYWORD, default=v)
            for p, v in zip(a.args, defaults)
        )
        params = sig.bind(
            *[literal(v) for v in call.args],
            **{k.arg: literal(k.value) for k in call.keywords},
        )
        params.apply_defaults()
    except (TypeError, ValueError) as exc:
        raise Unsupported("Expected literal build arguments") from exc
    env = dict(params.arguments)
    require(not env.keys() & {"torch", "CUDAExtension", "os"}, "Shadowed build helper")
    require(
        len({k.arg for k in call.keywords}) == len(call.keywords), "Repeated keyword"
    )
    marker = object()
    env["CUDAExtension"] = marker
    budget = 1024

    def evaluate(node):
        nonlocal budget
        budget -= 1
        require(budget >= 0, "Excessive build expression")
        if isinstance(node, ast.Name):
            require(node.id in env, "Unresolved build variable")
            return env[node.id]
        if isinstance(node, ast.Constant) and (
            type(node.value) is str or node.value is None
        ):
            return node.value
        if isinstance(node, (ast.List, ast.Tuple)):
            return [evaluate(x) for x in node.elts]
        if isinstance(node, ast.Dict):
            return {evaluate(k): evaluate(v) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.BinOp):
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Add):
                return concat(left, right)
            if isinstance(node.op, ast.Mod) and left == "%s.%s":
                return dotted(right)
        if isinstance(node, ast.ListComp) and len(node.generators) == 1:
            g = node.generators[0]
            require(
                not g.ifs
                and not g.is_async
                and isinstance(g.target, ast.Name)
                and g.target.id not in env
            )
            values = evaluate(g.iter)
            require(type(values) is list and len(values) <= 64)
            items = []
            for item in values:
                env[g.target.id] = item
                items.append(evaluate(node.elt))
                del env[g.target.id]
            return items
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and env.get(node.func.id) is marker:
                require(len(node.args) <= 2)
                opts = dict(zip(("name", "sources"), map(evaluate, node.args)))
                for k in node.keywords:
                    require(
                        k.arg
                        in (
                            "name",
                            "sources",
                            "include_dirs",
                            "define_macros",
                            "extra_compile_args",
                        )
                        and k.arg not in opts,
                        "Unknown extension option",
                    )
                    opts[k.arg] = evaluate(k.value)
                return (marker, opts)
            require(not node.keywords)
            if ast.unparse(node.func) == "os.path.join":
                parts = []
                for x in node.args:
                    if isinstance(x, ast.Starred):
                        elements = evaluate(x.value)
                        require(type(elements) is list)
                        parts.extend(elements)
                    else:
                        parts.append(evaluate(x))
                require(
                    1 <= len(parts) <= 32
                    and all(
                        type(s) is str and len(s) <= 512 and not s.startswith("/")
                        for s in parts
                    )
                )
                return "/".join(s for s in parts if s)
            if isinstance(node.func, ast.Attribute):
                base = evaluate(node.func.value)
                values = [evaluate(x) for x in node.args]
                if node.func.attr == "format" and base == "{}.{}":
                    return dotted(values)
                if node.func.attr == "split" and type(base) is str and values == ["."]:
                    return base.split(".")
        raise Unsupported("Unknown build expression")

    def statements(nodes):
        for n in nodes:
            if isinstance(n, ast.If):
                # Resolve only predicates whose value on the CUDA target is
                # determined. In particular no environment reads are executed.
                require(cuda_branch(n.test), "Unknown build condition")
                statements(n.body)
            elif isinstance(n, ast.Assign) and len(n.targets) == 1:
                target = n.targets[0]
                v = evaluate(n.value)
                if isinstance(target, ast.Name):
                    env[target.id] = v
                elif isinstance(target, ast.Subscript):
                    d = evaluate(target.value)
                    key = evaluate(target.slice)
                    require(type(d) is dict and type(key) is str)
                    d[key] = v
                else:
                    raise Unsupported("Expected local build variable")
            elif (
                isinstance(n, ast.AugAssign)
                and isinstance(n.op, ast.Add)
                and isinstance(n.target, ast.Name)
            ):
                lhs = evaluate(n.target)
                require(type(lhs) is list)
                lhs[:] = concat(lhs, evaluate(n.value))
            else:
                raise Unsupported("Unsupported build statement")

    require(
        fn.body and isinstance(fn.body[-1], ast.Return),
        "Expected a direct extension return",
    )
    statements(fn.body[:-1])
    result = evaluate(fn.body[-1].value)
    require(
        type(result) is tuple and len(result) == 2 and result[0] is marker,
        "Expected CUDAExtension",
    )
    spec = result[1]
    if spec.get("name") == requested:
        return spec


def literal(node):
    if isinstance(node, ast.JoinedStr) and all(
        isinstance(n, ast.Constant) for n in node.values
    ):
        return "".join(n.value for n in node.values)
    if isinstance(node, (ast.List, ast.Tuple)):
        require(len(node.elts) <= 64)
        return [literal(v) for v in node.elts]
    require(
        isinstance(node, ast.Constant)
        and (type(node.value) is str or node.value is None),
        "Expected literal build arguments",
    )
    return node.value


def dotted(values):
    require(
        type(values) is list
        and len(values) == 2
        and all(type(v) is str for v in values)
    )
    module, name = values
    require(module == "." or all(s.isidentifier() for s in module.split(".")))
    return name if module == "." else module + "." + name


def concat(a, b):
    require(type(a) is type(b) is list and len(a) + len(b) <= 64)
    return a + b


def cuda_branch(test):
    if isinstance(test, ast.BoolOp):
        if isinstance(test.op, ast.Or):
            return cuda_branch(test.values[0])
        return all(cuda_branch(v) for v in test.values)
    return ast.unparse(test) in (
        "torch.cuda.is_available()",
        "torch.version.cuda is not None",
    )


def flags(spec):
    """Map checked name/value macros into options for both translation units."""
    opts = spec.get("extra_compile_args", {})
    macros = spec.get("define_macros", [])
    require(
        type(opts) is dict
        and not opts.keys() - {"cxx", "nvcc"}
        and type(macros) is list
    )
    common = []
    for pair in macros:
        require(type(pair) in (list, tuple) and len(pair) == 2)
        key, value = pair
        require(type(key) is str and (value is None or type(value) is str))
        common.append("-D" + key + ("" if value is None else "=" + value))

    def get(key):
        values = opts.get(key, [])
        require(type(values) in (list, tuple) and all(type(f) is str for f in values))
        return common + list(values)

    return dict(extra_cflags=get("cxx"), extra_cuda_cflags=get("nvcc"))
