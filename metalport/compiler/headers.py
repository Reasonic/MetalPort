"""Expand bounded, project-local extension headers before the Clang frontend."""
from pathlib import Path
import re

from .ir import require


def expand(path, source, *, root=None, includes=()):
    """Read quoted headers relative to their including file. Clang itself still has no include path."""
    once=set()
    total=0

    def visit(text,stack):
        nonlocal total
        total+=len(text)
        require(total<=131072 and len(stack)<=12,'Header graph exceeds compiler bounds')
        result=[]
        for line in text.split('\n'):
            match=re.fullmatch(r'[ \t]*#[ \t]*include[ \t]*"([^"]+)"[ \t]*(?://.*)?',line)
            if match is None:
                if re.fullmatch(r'[ \t]*#[ \t]*pragma[ \t]+once[ \t]*',line):
                    once.add(stack[-1])
                else:
                    result.append(line)
                continue
            name=match[1]
            parts=name.split('/')
            child=stack[-1].parent
            while root is not None and parts and parts[0]=='..':
                require(child!=root and child.is_relative_to(root),'Header escapes the source project')
                child=child.parent
                parts.pop(0)
            require(len(parts)<=12 and len(name)<=512 and
                    all(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.-]{0,99}',part) for part in parts)
                    and name.endswith(('.h','.hpp','.cuh','.inc')), 'Expected a project header')
            search = (child,) if name.startswith('../') else (child, *includes)
            for folder in search:
                child = folder
                for part in parts:
                    child=child/part
                    require(not child.is_symlink(),'Unexpected linked project path')
                if child.exists():
                    break
            if name == "cuda_fp16.h" and not child.exists():
                result.append("#include <cuda_fp16.h>")
                continue
            if child in once:
                continue
            require(child not in stack,'Recursive header include')
            require(not child.is_symlink() and child.is_file() and child.stat().st_size<=65536,
                    'Missing, linked or oversized header')
            result.append(visit(child.read_text(encoding='utf-8'),stack+(child,)))
        return '\n'.join(result)

    return visit(source,(Path(path).resolve(),))
