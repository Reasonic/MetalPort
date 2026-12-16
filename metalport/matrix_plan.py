"""Recognize masked matrix products using two tile axes and an optional batch axis."""
import ast
from copy import deepcopy


def plan(node):
    """Match the full loop and memory contract. Return None on any unproved operation."""
    if not any(isinstance(stmt, ast.For) for stmt in node.body):
        return None
    try:
        return _parse(deepcopy(node))
    except (ValueError, IndexError):
        return None


def _parse(fn):
    def check(ok):
        if not ok:
            raise ValueError

    args = fn.args
    check(not (args.posonlyargs or args.defaults or args.vararg or args.kwonlyargs or args.kwarg))
    names = tuple(a.arg for a in args.args)
    batch = len(names)==18
    check(batch or len(names)==15)
    check(all(a.annotation is None for a in args.args[:-3]))
    check(all(a.annotation and ast.unparse(a.annotation)=='tl.constexpr' for a in args.args[-3:]))
    strides = 'abh am ak bbh bk bn cbh cm cn' if batch else 'am ak bk bn cm cn'
    symbols = dict(zip(names, ('A B C M N K '+strides+' BM BN BK').split()))
    reserved = {'tl','range','triton'}
    check(len(symbols)==len(names) and not reserved.intersection(symbols))

    def bind(var, role):
        check(isinstance(var,ast.Name) and var.id not in symbols and var.id not in reserved)
        symbols[var.id] = role

    def matches(expr, *allowed):
        # Free variables cannot impersonate canonical local names.
        for n in ast.walk(expr):
            if isinstance(n,ast.Name):
                n.id = symbols.get(n.id,n.id if n.id in reserved else '?')
        return ast.unparse(expr) in allowed

    def take(seq, role, *expressions):
        stmt = seq.pop(0)
        check(isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and matches(stmt.value,*expressions))
        bind(stmt.targets[0],role)

    body = fn.body
    if ast.get_docstring(fn) is not None:
        body.pop(0)
    if batch:
        take(body,'z','tl.program_id(2)','tl.program_id(axis=2)')
    for axis, (var, block) in enumerate((('r','BM'), ('c','BN'))):
        take(body,var,*(f'tl.program_id({kw}{axis}) * {block} + tl.arange(0, {block})'
                        for kw in ('','axis=')))
    take(body,'acc','tl.zeros((BM, BN), dtype=tl.float32)','tl.zeros((BM, BN), tl.float32)')
    loop = body.pop(0)
    check(isinstance(loop,ast.For) and not loop.orelse and
          matches(loop.iter,'range(0, tl.cdiv(K, BK))','range(tl.cdiv(K, BK))'))
    bind(loop.target,'p')
    take(loop.body,'k','p * BK + tl.arange(0, BK)')

    def base(ptr):
        return ptr+' + z * '+ptr.lower()+'bh' if batch else ptr

    for role,ptr,addr,mask in (
        ('a','A','r[:, None] * am + k[None, :] * ak','(r[:, None] < M) & (k[None, :] < K)'),
        ('b','B','k[:, None] * bk + c[None, :] * bn','(k[:, None] < K) & (c[None, :] < N)')):
        take(loop.body,role,*(f'tl.load({base(ptr)} + {addr}, mask={mask}, other={fill})'
                              for fill in ('0','0.0')))
    check(len(loop.body)==1)
    stmt = loop.body[0]
    if isinstance(stmt,ast.AugAssign):
        check(isinstance(stmt.op,ast.Add) and matches(stmt.target,'acc') and matches(stmt.value,'tl.dot(a, b)'))
    else:
        check(isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and matches(stmt.targets[0],'acc')
              and matches(stmt.value,'tl.dot(a, b, acc)','acc + tl.dot(a, b)'))
    activation = 'identity'
    if len(body)==2:
        stmt = body.pop(0)
        check(isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and matches(stmt.targets[0],'acc'))
        choices = {'tl.maximum(acc, 0.0)':'relu','tl.maximum(acc, 0)':'relu',
                   'acc * tl.sigmoid(acc)':'silu','tl.sigmoid(acc)':'sigmoid'}
        check(matches(stmt.value,*choices))
        activation = choices[ast.unparse(stmt.value)]
    check(len(body)==1 and isinstance(body[0],ast.Expr) and matches(body[0].value,
          f"tl.store({base('C')} + r[:, None] * cm + c[None, :] * cn, acc, mask=(r[:, None] < M) & (c[None, :] < N))"))
    return names, batch, activation
