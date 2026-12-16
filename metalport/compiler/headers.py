"""Expand bounded, project-local extension headers before the Clang frontend."""
from pathlib import Path
import re

from .ir import require


def expand(path, source):
    """Only quoted siblings can be read. Clang itself still has no include path."""
    root=Path(path).resolve().parent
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
            require(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.-]{0,99}\.(?:h|hpp|cuh)',name),
                    'Expected a sibling project header')
            child=root/name
            if child in once:
                continue
            require(child not in stack,'Recursive header include')
            require(not child.is_symlink() and child.is_file() and child.stat().st_size<=65536,
                    'Missing, linked or oversized header')
            result.append(visit(child.read_text(encoding='utf-8'),stack+(child,)))
        return '\n'.join(result)

    return visit(source,(Path(path).resolve(),))
