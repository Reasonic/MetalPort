"""Link restricted host programs across separately parsed C++ and CUDA units."""

from pathlib import Path
import json
from types import SimpleNamespace

from .extension import bindings, children, functions, make_host, typ, unit
from .frontend import clang, link_device
from .headers import expand
from .ir import require
from ..runtime import Unsupported


def _qualify(node, prefix, constants):
    # Clang AST IDs are process-local addresses. Never merge them directly.
    if isinstance(node, dict):
        if (
            node.get("kind") == "DeclRefExpr"
            and node["referencedDecl"].get("id") in constants
        ):
            node["integer_literal"] = constants[node["referencedDecl"]["id"]]
        for key, value in node.items():
            if key == "id" and isinstance(value, str):
                node[key] = prefix + value
            else:
                _qualify(value, prefix, constants)
    elif isinstance(node, list):
        for child in node:
            _qualify(child, prefix, constants)


def _exports(nodes, devices, ir, names=None, classes=None):
    if names is None:
        names = bindings(nodes, None)
    classes = classes or {}
    require(not (classes.keys() & names.keys()), "Duplicate symbol")
    require(
        (names or classes)
        and all(n.isidentifier() and not n.startswith("__") for n in names)
    )
    exports = {}
    errors = {}

    def reject(reason):
        def unavailable(*args, **kwargs):
            raise Unsupported(reason)

        return unavailable

    for public, target in names.items():
        signatures = {
            (n.get("mangledName"), typ(n)) for n in nodes if n.get("name") == target
        }
        require(len(signatures) == 1, "Ambiguous host signature " + target)
        choices = [
            n
            for n in nodes
            if n.get("name") == target
            and any(c["kind"] == "CompoundStmt" for c in children(n))
        ]
        require(len(choices) == 1, "Missing or duplicate host definition")
        try:
            exports[public] = make_host(choices[0], devices, ir, nodes)
        except Unsupported as exc:
            errors[public] = str(exc)
            exports[public] = reject(str(exc))
    if classes:
        from .classes import build

        for name, plan in classes.items():
            exports[name] = build(plan, devices, ir, nodes)
    if not classes and len(errors) == len(names):
        raise Unsupported(str(errors))
    return SimpleNamespace(**exports)


def resolve_project(paths, options, *, _names=None):
    from .extension import build_flags

    paths = [Path(p) for p in paths]
    require(
        1 <= len(paths) <= 24 and all(p.suffix in (".cpp", ".cc", ".cu") for p in paths)
    )
    require(1 <= sum(p.suffix == ".cu" for p in paths) <= 12)
    require(
        all(
            p.is_file() and not p.is_symlink() and p.stat().st_size <= 131072
            for p in paths
        )
    )
    absolute = [p.resolve() for p in paths]
    require(len(set(absolute)) == len(paths), "Repeated project unit")
    # Only a directory that contains an explicit host file can authorize
    # parent-relative includes from its descendant source directories.
    roots = {p.parent for p in absolute if p.suffix in (".cpp", ".cc")}
    options = dict(options)
    directories = options.pop("extra_include_paths", ())
    require(type(directories) in (list, tuple) and len(directories) <= 8)
    includes = []
    for item in directories:
        require(isinstance(item, (str, Path)))
        directory = Path(item).absolute()
        require(
            directory.resolve() == directory
            and directory.is_dir()
            and any(
                directory.parent in (p, p.parent) and p.parent != p.parent.parent
                for p in roots
            ),
            "Expected local extension include directory",
        )
        includes.append(directory)
    flags = build_flags(options)
    nodes, devices, modules = [], {}, []
    classes = {}
    seen = {}
    total = 0
    for ix, path in enumerate(absolute):
        root = next((p for p in reversed(path.parents) if p in roots), path.parent)
        cuda = path.suffix == ".cu"
        source = expand(
            path, path.read_text(encoding="utf-8"), root=root, includes=includes
        )
        total += len(source)
        require(total <= 524288, "Extension project exceeds source limit")
        key = "extra_cuda_cflags" if cuda else "extra_cflags"
        text = flags[key] + unit(source)
        ast = json.loads(clang(text, ast="device"))
        local = list(functions(ast))
        if "class_" in source and _names is None:
            from .classes import extract

            extra = extract(ast, local)
            require(not classes.keys() & extra.keys())
            classes.update(extra)
        constants = {
            n["id"]: int(children(n)[0]["value"])
            for n in children(ast)
            if n["kind"] == "VarDecl"
            and typ(n) == "const int"
            and children(n)
            and all(a["kind"] == "CUDAConstantAttr" for a in children(n)[1:])
            and children(n)[0]["kind"] == "IntegerLiteral"
            and typ(children(n)[0]) == "int"
        }
        _qualify(local, str(ix) + ":", constants)
        for fn in local:
            attrs = {c["kind"] for c in children(fn)}
            symbol = fn.get("mangledName")
            if "CUDAGlobalAttr" in attrs and symbol:
                require(cuda, "Unexpected kernel declaration")
                devices[fn["id"]] = symbol
            if not symbol or "CompoundStmt" not in attrs:
                continue
            # Inline definitions from the declaration ABI and shared headers
            # may recur. Bind an inline call to its own translation unit.
            require(
                symbol not in seen or (seen[symbol] and fn.get("inline")),
                "Duplicate non-inline definition " + symbol,
            )
            seen[symbol] = bool(fn.get("inline"))
        nodes.extend(local)
        if cuda:
            modules.append(clang(text))
    try:
        return _exports(nodes, devices, link_device(tuple(modules)), _names, classes)
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise Unsupported("Unsupported or ambiguous host project") from exc


def declaration(path, name):
    """Recognize local extension declarations. Never import or run setup.py."""
    import ast

    if not path.is_file() or path.is_symlink() or path.stat().st_size > 65536:
        return
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (ValueError, SyntaxError):
        return
    imports = {
        (n.module, a.name)
        for n in tree.body
        if isinstance(n, ast.ImportFrom) and not n.level
        for a in n.names
        if not a.asname
    }
    constructors = set()
    if ("torch.utils.cpp_extension", "CUDAExtension") in imports:
        constructors.add("CUDAExtension")
    if ("torch.utils", "cpp_extension") in imports:
        constructors.add("cpp_extension.CUDAExtension")
    if not constructors and any(
        isinstance(n, ast.ImportFrom)
        and not n.level
        and n.module == "torch.utils.cpp_extension"
        and [(a.name, a.asname) for a in n.names] == [("CUDAExtension", None)]
        for stmt in tree.body
        if isinstance(stmt, ast.FunctionDef)
        for n in ast.walk(stmt)
    ):
        constructors.add("CUDAExtension")
    if ("setuptools", "setup") not in imports or not constructors:
        return
    from .build_factory import guarded_body, factory

    if not any(
        isinstance(n, ast.Constant) and n.value in (name, name.rsplit(".", 1)[-1])
        for n in ast.walk(tree)
    ):
        return
    matches = []
    for stmt in guarded_body(tree):
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            continue
        call = stmt.value
        if not isinstance(call.func, ast.Name) or call.func.id != "setup":
            continue
        for kw in call.keywords:
            if kw.arg == "ext_modules" and isinstance(kw.value, ast.Call):
                spec = factory(tree, kw.value, name, directory=path.parent)
                if spec is not None:
                    matches.append(spec)
                continue
            if kw.arg != "ext_modules" or not isinstance(
                kw.value, (ast.List, ast.Tuple)
            ):
                continue
            for ext in kw.value.elts:
                if (
                    isinstance(ext, ast.Call)
                    and isinstance(ext.func, ast.Name)
                    and ext.func.id != "CUDAExtension"
                ):
                    from . import split_exports

                    spec = split_exports.declaration(tree, ext, path.parent, name)
                    if spec is None:
                        spec = factory(tree, ext, name)
                    if spec is not None:
                        matches.append(spec)
                    continue
                if not (
                    isinstance(ext, ast.Call)
                    and ast.unparse(ext.func) in constructors
                    and len(ext.args) <= 2
                ):
                    continue
                args = dict(zip(("name", "sources"), ext.args))
                if any(
                    k.arg in args
                    or k.arg
                    not in (
                        "name",
                        "sources",
                        "extra_compile_args",
                        "include_dirs",
                        "define_macros",
                    )
                    for k in ext.keywords
                ):
                    continue
                args.update((k.arg, k.value) for k in ext.keywords)
                if (
                    isinstance(args.get("name"), ast.Constant)
                    and args["name"].value == name
                ):
                    from .build_paths import options

                    matches.append(options(path, tree, stmt, args))
    require(len(matches) <= 1, "Duplicate extension declaration")
    return matches[0] if matches else None


def route(tree, plan, path, root):
    import ast
    from importlib.machinery import PathFinder
    import sys

    # Extension imports are often guarded to explain how to build the op.
    bodies = [tree.body] + [s.body for s in tree.body if isinstance(s, ast.Try)]
    for body, i, stmt in ((b, i, s) for b in bodies for i, s in enumerate(b)):
        if not isinstance(stmt, ast.Import) or len(stmt.names) != 1:
            continue
        item = stmt.names[0]
        name = item.name
        if (
            not all(part.isidentifier() for part in name.split("."))
            or ("." in name and not item.asname)
            or name in sys.modules
            or name.split(".")[0] in sys.stdlib_module_names
            or PathFinder.find_spec(name, [str(path.parent), str(root), *sys.path])
            is not None
        ):
            continue
        for parent in path.resolve().parents:
            if not parent.is_relative_to(root):
                break
            if "." in name:
                package = parent.joinpath(*name.split(".")[:-1])
                if (
                    not package.is_dir()
                    or package.resolve() != package
                    or PathFinder.find_spec(name, [str(package)]) is not None
                ):
                    continue
            if declaration(parent / "setup.py", name):
                plan.note(stmt, "adapter", f"Local CUDAExtension {name}")
                call = plan.helper_call(
                    stmt,
                    "project_extension",
                    [ast.Constant(str(parent)), ast.Constant(name)],
                )
                body[i] = ast.copy_location(
                    ast.Assign([ast.Name(item.asname or name, ast.Store())], call), stmt
                )
                break


def load_declared(root, directory, name):
    from .build_paths import local
    from .build_factory import flags

    folder = Path(directory)
    require(
        folder.resolve() == folder and folder.is_relative_to(root),
        "Extension outside project",
    )
    spec = declaration(folder / "setup.py", name)
    require(
        spec and type(spec.get("sources")) in (list, tuple), "Missing extension sources"
    )
    # Some package-local setup files are meant to be called from the
    # repository root and spell every path with that package prefix.
    source_root = folder
    prefix = folder.relative_to(root).as_posix() + "/"
    if (
        folder != root
        and name.startswith(prefix[:-1].replace("/", ".") + ".")
        and all(type(f) is str and f.startswith(prefix) for f in spec["sources"])
    ):
        source_root = root
    paths = [local(source_root, file) for file in spec["sources"]]
    if spec.get("split"):
        from .split_exports import load

        return load(paths, flags(spec))
    includes = spec.get("include_dirs", [])
    require(type(includes) is list and len(includes) <= 8)
    extra = (
        {"extra_include_paths": [local(folder, d) for d in includes]}
        if includes
        else {}
    )
    require(1 <= len(paths) <= 24 and any(p.suffix == ".cu" for p in paths))
    return resolve_project(paths, {**extra, **flags(spec)})


def missing_module(fullname, search, session, stack):
    """Serve a missing local binary extension through the normal import protocol."""
    import sys
    from importlib.util import spec_from_loader

    if not search or fullname in sys.modules:
        return
    leaf = fullname.rsplit(".", 1)[-1]
    if not leaf.isidentifier() or leaf.startswith("__"):
        return
    root = session.root
    for entry in search:
        package = Path(entry).absolute()
        if not package.is_relative_to(root) or package.resolve() != package:
            continue
        for folder in (package, *package.parents) if "." in fullname else (package,):
            if not folder.is_relative_to(root):
                break
            setup = folder / "setup.py"
            if not setup.is_file():
                continue
            for name in dict.fromkeys(
                [fullname, ".".join((*package.relative_to(folder).parts, leaf))]
            ):
                if declaration(setup, name):
                    return spec_from_loader(
                        fullname, _Loader(session, stack, folder, name)
                    )


class _Loader:
    def __init__(self, session, stack, folder, name):
        self.session = session
        self.stack = stack
        self.folder = folder
        self.name = name

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        from ..placement import project_extension, _active
        import sys

        require(_active.get() is self.session)
        target = project_extension(str(self.folder), self.name)

        def wrap(fn):
            state = self.session

            def invoke(*args, **kwargs):
                require(
                    _active.get() is state, "Extension outside its inference session"
                )
                return fn(*args, **kwargs)

            state.__dict__.setdefault("_extension_functions", set()).add(invoke)
            return invoke

        for key, fn in vars(target).items():
            setattr(module, key, wrap(fn))
        fullname = module.__name__
        parent, _, leaf = fullname.rpartition(".")

        def cleanup():
            if sys.modules.get(fullname) is module:
                sys.modules.pop(fullname)
            pkg = sys.modules.get(parent)
            if pkg and vars(pkg).get(leaf) is module:
                delattr(pkg, leaf)

        self.stack.callback(cleanup)


def package_spec(root, fullname):
    """Resolve a declared package_dir without building or installing it."""
    import ast
    import sys
    from importlib.util import spec_from_file_location
    from .build_paths import local

    if (
        "." in fullname
        or fullname in sys.stdlib_module_names
        or not fullname.isidentifier()
    ):
        return
    script = root / "setup.py"
    if not script.is_file() or script.is_symlink() or script.stat().st_size > 65536:
        return
    text = script.read_text(encoding="utf-8")
    if "package_dir" not in text or fullname not in text:
        return
    from .build_factory import guarded_body

    try:
        tree = ast.parse(text)
    except (ValueError, SyntaxError):
        return
    for stmt in guarded_body(tree):
        if (
            not isinstance(stmt, ast.Expr)
            or not isinstance(stmt.value, ast.Call)
            or ast.unparse(stmt.value.func) != "setup"
        ):
            continue
        keys = {k.arg: k.value for k in stmt.value.keywords}
        if not isinstance(keys.get("package_dir"), ast.Dict) or not isinstance(
            keys.get("packages"), ast.List
        ):
            continue
        try:
            packages = ast.literal_eval(keys["packages"])
            folders = ast.literal_eval(keys["package_dir"])
        except (ValueError, TypeError):
            continue
        if (
            len(folders) == len(keys["package_dir"].keys)
            and fullname in packages
            and fullname in folders
            and type(folders[fullname]) is str
        ):
            # Only activate for an actual declared extension of this package.
            if not any(
                isinstance(n, ast.Constant)
                and type(n.value) is str
                and n.value.startswith(fullname + ".")
                and n.value[len(fullname) + 1 :].isidentifier()
                and declaration(script, n.value)
                for n in ast.walk(keys.get("ext_modules", ast.List(elts=[])))
            ):
                continue
            file = local(root, folders[fullname] + "/__init__.py")
            if file.is_file():
                return spec_from_file_location(fullname, file)


def declared_version(directory, name):
    import ast
    from .build_factory import guarded_body

    path = Path(directory) / "setup.py"
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 65536:
        return
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for stmt in guarded_body(tree):
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and ast.unparse(stmt.value.func) == "setup"
        ):
            fields = {
                kw.arg: kw.value.value
                for kw in stmt.value.keywords
                if isinstance(kw.value, ast.Constant)
            }
            if fields.get("name") == name and type(fields.get("version")) is str:
                return fields["version"]
