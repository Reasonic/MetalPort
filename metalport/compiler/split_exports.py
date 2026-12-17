"""Discover direct tensor exports in mixed pybind packages, one unit at a time."""

import ast
import re
from types import SimpleNamespace

from .build_paths import local
from .build_factory import cuda_branch
from .ir import require
from ..runtime import Unsupported


def declaration(tree, ext, root, name):
    """Recognize a device-selected extension with a one-level source glob."""
    if not (
        isinstance(ext.func, ast.Name)
        and len(ext.args) == 2
        and isinstance(ext.args[0], ast.Constant)
        and ext.args[0].value == name
        and isinstance(ext.args[1], ast.Name)
    ):
        return
    if not any(
        isinstance(s, ast.Assign)
        and len(s.targets) == 1
        and ast.unparse(s.targets[0]) == ext.func.id
        and isinstance(s.value, ast.IfExp)
        for s in tree.body
    ):
        return

    def literal(node):
        try:
            return ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError) as exc:
            raise Unsupported("Expected literal build options") from exc

    env = {}
    files = None
    source_name = ext.args[1].id

    def expr(n):
        if isinstance(n, ast.Constant) and type(n.value) is str:
            return n.value
        if isinstance(n, ast.Name):
            return env.get(n.id)
        if isinstance(n, ast.JoinedStr):
            parts = [
                expr(v.value)
                if isinstance(v, ast.FormattedValue)
                and v.conversion == -1
                and v.format_spec is None
                else expr(v)
                for v in n.values
            ]
            if all(type(v) is str for v in parts):
                return "".join(parts)
        if (
            isinstance(n, ast.Call)
            and ast.unparse(n.func) == "os.path.join"
            and not n.keywords
        ):
            parts = [expr(a) for a in n.args]
            if all(type(v) is str and v and "/" not in v for v in parts):
                return "/".join(parts)

    def matches(node, var, suffix=None):
        if isinstance(node, ast.BoolOp):
            items = [matches(n, var, suffix) for n in node.values]
            return any(items) if isinstance(node.op, ast.Or) else all(items)
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            lhs = expr(node.left)
            require(lhs == "cuda")
            rhs = literal(node.comparators[0])
            if isinstance(node.ops[0], ast.Eq) and type(rhs) is str:
                return lhs == rhs
            if isinstance(node.ops[0], ast.In) and type(rhs) is list:
                return lhs in rhs
        if (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) == var + ".endswith"
            and len(node.args) == 1
            and not node.keywords
        ):
            expected = expr(node.args[0])
            require(expected in ("_cuda.cu", "_cpu.cpp"))
            return expected == suffix
        raise Unsupported("Unsupported device source filter")

    for stmt in tree.body:
        if isinstance(stmt, ast.If) and cuda_branch(stmt.test):
            for item in stmt.body:
                if (
                    isinstance(item, ast.Assign)
                    and len(item.targets) == 1
                    and isinstance(item.targets[0], ast.Name)
                ):
                    env[item.targets[0].id] = expr(item.value)
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            key = stmt.targets[0].id
            value = stmt.value
            if (
                key == ext.func.id
                and isinstance(value, ast.IfExp)
                and ast.unparse(value.body) == "CUDAExtension"
                and ast.unparse(value.orelse) == "CppExtension"
            ):
                env[key] = matches(value.test, "")
            elif (
                key == source_name
                and isinstance(value, ast.List)
                and len(value.elts) == 1
            ):
                files = [expr(value.elts[0])]
            elif any(
                k.arg == "extra_compile_args" and ast.unparse(k.value) == key
                for k in ext.keywords
            ):
                env[key] = literal(value)
        if (
            isinstance(stmt, ast.For)
            and files
            and isinstance(stmt.target, ast.Name)
            and isinstance(stmt.iter, ast.Call)
            and ast.unparse(stmt.iter.func) == "glob.glob"
        ):
            var = stmt.target.id
            require(
                len(stmt.iter.args) == 1 and not stmt.iter.keywords and not stmt.orelse
            )
            pattern = expr(stmt.iter.args[0])
            require(type(pattern) is str and pattern.endswith("/**/*"))
            folder = local(root, pattern[:-5])
            require(folder.is_dir())
            require(len(stmt.body) == 1 and isinstance(stmt.body[0], ast.If))
            guard = stmt.body[0]
            require(
                not guard.orelse
                and len(guard.body) == 1
                and ast.unparse(guard.body[0]) == f"{source_name}.append({var})"
            )
            require(
                matches(guard.test, var, "_cuda.cu")
                and not matches(guard.test, var, ".other")
            )
            # Only CUDA providers can satisfy these CUDA exports. Never
            # execute the package's CPU build or follow a linked directory.
            seen = 0
            for sub in folder.iterdir():
                seen += 1
                require(seen <= 4096 and not sub.is_symlink())
                if not sub.is_dir() or sub.name.startswith("."):
                    continue
                for file in sub.iterdir():
                    seen += 1
                    require(seen <= 4096 and not file.is_symlink())
                    if file.name.endswith("_cuda.cu") and not file.name.startswith("."):
                        require(file.is_file() and len(files) < 64)
                        files.append(file.relative_to(root).as_posix())
    if env.get(ext.func.id) is not True:
        return
    require(
        files and len(files) > 1 and type(files[0]) is str and files[0].endswith(".cu")
    )
    require(len(ext.keywords) == 1 and ext.keywords[0].arg == "extra_compile_args")
    flags = env.get(ast.unparse(ext.keywords[0].value))
    require(type(flags) is dict and not flags.keys() - {"cxx", "nvcc"})
    require(
        all(
            type(items) in (list, tuple) and all(type(item) is str for item in items)
            for items in flags.values()
        )
    )
    require(
        all(
            f in ("-g", "-O3", "-fopenmp", "-lgomp", "-std=c++17")
            for f in flags.get("cxx", [])
        )
    )
    return dict(
        sources=files, split=True, extra_compile_args={"nvcc": flags.get("nvcc", [])}
    )


def load(paths, options):
    from .project import resolve_project
    from ..runtime import record

    def read(p):
        require(p.is_file() and not p.is_symlink() and p.stat().st_size <= 131072)
        return p.read_text(encoding="utf-8")

    require(1 < len(paths) <= 64 and len(set(paths)) == len(paths))
    manifest = read(paths[0])
    match = re.fullmatch(
        r"(?:\s*#include[^\n]*\n)*\s*PYBIND11_MODULE\(TORCH_EXTENSION_NAME,\s*(\w+)\)\s*\{([^{}#]*)\}\s*",
        manifest,
    )
    require(match, "Expected a flat pybind registration unit")
    entries = {}
    for stmt in match[2].split(";"):
        line = stmt.strip()
        if not line:
            continue
        if line.startswith("py::class_<"):
            continue
        m = re.fullmatch(
            rf'{match[1]}\.def\("([A-Za-z]\w*)",\s*&([A-Za-z]\w*)(,.*)?\)', line, re.S
        )
        require(m and m[1] not in entries, "Invalid or duplicate module binding")
        entries[m[1]] = m[2] if not m[3] else None
    total = 0
    providers = {}
    for file in paths[1:]:
        text = read(file)
        total += len(text)
        require(total <= 2**21)
        for key in re.findall(
            r"^\s*(?:at::Tensor|torch::Tensor|void)\s+([A-Za-z]\w*)\s*\(", text, re.M
        ):
            if key in entries.values():
                providers.setdefault(key, []).append(file)
    cache = {}

    def make(public, target):
        def call(*args):
            matches = providers.get(target, ())
            require(len(matches) == 1, "Expected one CUDA provider for " + public)
            if public not in cache:
                mod = resolve_project(matches, options, _names={public: target})
                cache[public] = getattr(mod, public)
                record("compiler/split_export")
            return cache[public](*args)

        return call

    return SimpleNamespace(
        **{k: make(k, v) for k, v in entries.items() if v in providers}
    )
