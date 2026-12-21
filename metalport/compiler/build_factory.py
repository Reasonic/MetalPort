"""Read a bounded CUDAExtension factory without importing the build script."""

import ast
import inspect
from pathlib import Path
from .ir import require
from ..runtime import Unsupported


def guarded_body(tree):
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.If)
            and ast.unparse(stmt.test) == "__name__ == '__main__'"
        ):
            for call in stmt.body:
                yield call
                # A common packaging convention is a zero-argument main
                # wrapper containing setup(...). Do not evaluate metadata.
                if (
                    isinstance(call, ast.Expr)
                    and isinstance(call.value, ast.Call)
                    and not (call.value.args or call.value.keywords)
                ):
                    defs = [
                        n
                        for n in tree.body
                        if isinstance(n, ast.FunctionDef)
                        and isinstance(call.value.func, ast.Name)
                        and n.name == call.value.func.id
                    ]
                    if (
                        len(defs) == 1
                        and not defs[0].decorator_list
                        and not ast.unparse(defs[0].args)
                    ):
                        yield from defs[0].body
        else:
            yield stmt


def factory(tree, call, requested, *, directory=None):
    """Interpret local data operations on literal build arguments only."""
    if not isinstance(call.func, ast.Name):
        return
    if directory is None and not any(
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
    qualified = any(
        isinstance(n, ast.ImportFrom)
        and n.module == "torch.utils"
        and not n.level
        and any(a.name == "cpp_extension" and not a.asname for a in n.names)
        for n in tree.body
    )
    marker = object()
    env["CUDAExtension"] = marker
    cpu_marker = object()
    env["CppExtension"] = cpu_marker
    if directory is not None:
        env["__file__"] = directory / "setup.py"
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
            ctor = ast.unparse(node.func)
            if (
                (qualified and ctor == "cpp_extension.CppExtension")
                or ctor == "CppExtension"
            ) and directory is not None:
                # Ignore only a separate CPU sibling. Never evaluate its build
                # flags or silently substitute it for the requested target.
                require(
                    len(node.args) == 1
                    and isinstance(node.args[0], ast.Constant)
                    and type(node.args[0].value) is str
                    and node.args[0].value != requested
                )
                return (cpu_marker, None)
            if (
                isinstance(node.func, ast.Name)
                and env.get(node.func.id) is marker
                or qualified
                and ctor == "cpp_extension.CUDAExtension"
            ):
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
                    if (
                        k.arg == "extra_compile_args"
                        and directory is not None
                        and isinstance(k.value, ast.Call)
                        and isinstance(k.value.func, ast.Name)
                        and not (k.value.args or k.value.keywords)
                    ):
                        # Recognize a zero-argument flag helper whose CUDA
                        # branch is exactly an empty list. No helper execution.
                        funcs = [
                            t
                            for t in tree.body
                            if isinstance(t, ast.FunctionDef)
                            and t.name == k.value.func.id
                        ]
                        require(
                            len(funcs) == 1
                            and not ast.unparse(funcs[0].args)
                            and len(funcs[0].body) == 1
                            and [ast.unparse(t) for t in funcs[0].decorator_list]
                            in ([], ["lru_cache()"], ["lru_cache(None)"])
                            and isinstance(funcs[0].body[0], ast.If)
                            and ast.unparse(funcs[0].body[0].test)
                            == "torch.cuda.is_available()"
                            and [ast.unparse(t) for t in funcs[0].body[0].body]
                            == ["return []"],
                            "Unknown flag helper",
                        )
                        opts[k.arg] = {}
                    else:
                        opts[k.arg] = evaluate(k.value)
                return (marker, opts)
            require(not node.keywords)
            op = ast.unparse(node.func)
            if (
                directory is not None
                and len(node.args) == 1
                and op in ("os.path.abspath", "os.path.dirname", "glob.glob")
            ):
                from .build_paths import local

                arg = evaluate(node.args[0])
                if op == "os.path.abspath":
                    require(arg == directory / "setup.py")
                    return arg
                if op == "os.path.dirname":
                    require(arg == directory / "setup.py")
                    return directory
                require(
                    isinstance(arg, Path)
                    and arg.is_relative_to(directory)
                    and arg.name in ("*.cpp", "*.cu", "*.cc")
                )
                parent = arg.parent
                if parent != directory:
                    parent = local(directory, str(parent.relative_to(directory)))
                if not parent.exists():
                    return []
                require(parent.is_dir())
                files = []
                for i, item in enumerate(parent.iterdir()):
                    require(i < 4096, "Excessive source directory")
                    if item.name.startswith(".") or item.suffix != arg.name[1:]:
                        continue
                    require(
                        not item.is_symlink() and item.is_file() and len(files) < 24,
                        "Bad source file",
                    )
                    files.append(item)
                return sorted(files)
            if op == "os.path.join":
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
                        (
                            isinstance(s, Path)
                            and directory is not None
                            and s.is_relative_to(directory)
                        )
                        or (type(s) is str and len(s) <= 512 and not s.startswith("/"))
                        for s in parts
                    )
                )
                if any(isinstance(s, Path) for s in parts):
                    return Path(*parts)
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
            if (
                isinstance(n, ast.ImportFrom)
                and not n.level
                and n.module == "torch.utils.cpp_extension"
                and [(a.name, a.asname) for a in n.names] == [("CUDAExtension", None)]
            ):
                continue
            if isinstance(n, ast.If):
                # Resolve only predicates whose value on the CUDA target is
                # determined. In particular no environment reads are executed.
                require(
                    cuda_branch(n.test) or _nvcc_probe(tree, n.test),
                    "Unknown build condition",
                )
                statements(n.body)
            elif (
                isinstance(n, ast.Expr)
                and isinstance(n.value, ast.Call)
                and isinstance(n.value.func, ast.Attribute)
                and n.value.func.attr == "append"
                and isinstance(n.value.func.value, ast.Name)
                and len(n.value.args) == 1
                and not n.value.keywords
            ):
                target = evaluate(n.value.func.value)
                require(type(target) is list and len(target) < 24)
                value = evaluate(n.value.args[0])
                require(type(value) is tuple and value[0] is marker)
                target.append(value)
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
    if directory is not None:
        require(
            type(result) is list and 1 <= len(result) <= 24,
            "Expected a list of extensions",
        )
        matches = []
        for item in result:
            if type(item) is tuple and item[0] is cpu_marker:
                continue
            require(type(item) is tuple and len(item) == 2 and item[0] is marker)
            spec = item[1]
            if spec.get("name") != requested:
                continue
            for field in ("include_dirs", "sources"):
                values = spec.get(field, [])
                require(type(values) is list and len(values) <= 24)
                from .build_paths import local

                paths = [
                    v.relative_to(directory).as_posix() if isinstance(v, Path) else v
                    for v in values
                ]
                for path in paths:
                    local(directory, path)
                spec[field] = paths
            matches.append(spec)
        require(len(matches) <= 1, "Duplicate extension declaration")
        return matches[0] if matches else None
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


def _nvcc_probe(tree, test):
    """Recognize a compiler availability check without executing a subprocess."""
    if not (
        isinstance(test, ast.Call)
        and isinstance(test.func, ast.Name)
        and not test.args
        and not test.keywords
    ):
        return False
    probes = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == test.func.id
    ]
    if len(probes) != 1 or ast.unparse(probes[0].args) or len(probes[0].body) != 1:
        return False
    if [ast.unparse(n) for n in probes[0].decorator_list] not in (
        [],
        ["lru_cache(None)"],
    ):
        return False
    imports = {
        a.name
        for n in tree.body
        if isinstance(n, ast.ImportFrom) and n.module == "subprocess" and not n.level
        for a in n.names
        if not a.asname
    }
    expected = ast.parse("""try:
    call(["nvcc"], stdout=DEVNULL, stderr=DEVNULL)
    return True
except FileNotFoundError:
    return False""").body[0]
    return {"call", "DEVNULL"} <= imports and ast.dump(probes[0].body[0]) == ast.dump(
        expected
    )


def cuda_branch(test):
    if isinstance(test, ast.BoolOp):
        if isinstance(test.op, ast.Or):
            return cuda_branch(test.values[0]) or (
                len(test.values) == 2
                and ast.unparse(test.values[0]) == "os.environ.get('FORCE_CUDA')"
                and cuda_branch(test.values[1])
            )
        return all(cuda_branch(v) for v in test.values)
    return ast.unparse(test) in (
        "torch.cuda.is_available()",
        "torch.version.cuda is not None",
        "CUDA_HOME is not None",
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
