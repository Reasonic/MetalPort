"""Recognize masked per-row RMS dataflow, including the precision of the weight product."""
import ast


def _require(condition):
    if not condition:
        raise ValueError('outside row RMS grammar')


def plan(fn):
    try:
        return _parse(fn)
    except (ValueError,KeyError,AttributeError,IndexError,TypeError,RecursionError):
        return None


def _parse(fn):
    args=fn.args
    _require(not (args.defaults or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg))
    names=tuple(arg.arg for arg in args.args)
    _require(len(names)==len(set(names)) and 'tl' not in names and 'num_warps' not in names)
    ptrs={arg.arg for arg in args.args if arg.annotation is None}
    meta=set(names)-ptrs
    _require(len(ptrs)==4 and 6<=len(meta)<=8)
    _require(all(ast.unparse(arg.annotation)=='tl.constexpr' for arg in args.args if arg.arg in meta))
    strides={}
    scope={}
    roles={}
    stores=set()

    def identifier(node):
        _require(isinstance(node,ast.Name))
        return node.id

    def bind(role,key):
        _require(key not in roles.values() and role not in roles)
        roles[role]=key

    def constexpr(node):
        key=identifier(node)
        _require(key in meta)
        return key

    def access(node):
        _require(isinstance(node,ast.BinOp) and isinstance(node.op,ast.Add))
        _require(scope[identifier(node.right)]=='columns')
        key=identifier(node.left)
        _require(key in ptrs)
        return key

    def expr(node):
        if isinstance(node,ast.Name):
            return scope[node.id]
        if isinstance(node,ast.Compare):
            _require(len(node.ops)==1 and isinstance(node.ops[0],ast.Lt)
                     and expr(node.left)=='columns')
            bind('width',constexpr(node.comparators[0]))
            return 'mask'
        if isinstance(node,ast.BinOp):
            left=expr(node.left)
            if isinstance(node.op,ast.Div):
                _require(left=='sumsq' and identifier(node.right)==roles['width'])
                return 'mean'
            if isinstance(node.op,ast.Add) and left=='weight32':
                _require(isinstance(node.right,ast.Constant) and type(node.right.value) in (int,float)
                         and node.right.value==1)
                return 'unit_weight'
            right=expr(node.right)
            if isinstance(node.op,ast.Add):
                _require({left,right}=={'mean','eps'})
                return 'variance'
            _require(isinstance(node.op,ast.Mult))
            return {('x32','x32'):'square',('x32','inv'):'scaled',('inv','x32'):'scaled',
                    ('rounded','weight'):'weighted',('weight','rounded'):'weighted',
                    ('scaled','unit_weight'):'offset'}[left,right]
        _require(isinstance(node,ast.Call))
        a=node.args
        kw={k.arg:k.value for k in node.keywords}
        _require(len(kw)==len(node.keywords))
        op=ast.unparse(node.func)
        if op=='tl.program_id':
            _require(not kw and len(a)==1 and ast.unparse(a[0])=='0')
            return 'row'
        if op=='tl.arange':
            _require(not kw and len(a)==2 and ast.unparse(a[0])=='0')
            bind('block',constexpr(a[1]))
            return 'columns'
        if op=='tl.load':
            _require(len(a)==1 and set(kw)=={'mask','other'} and expr(kw['mask'])=='mask'
                     and ast.unparse(kw['other']) in ('0','0.0'))
            key=access(a[0])
            kind='x' if key in strides else 'weight'
            bind(kind,key)
            return kind
        if op=='tl.sum':
            _require(len(a)==1 and set(kw)=={'axis'} and ast.unparse(kw['axis'])=='0'
                     and expr(a[0])=='square')
            return 'sumsq'
        if op=='tl.full':
            _require(not kw and len(a)==3 and ast.unparse(a[0])=='()' and ast.unparse(a[2])=='tl.float32')
            bind('eps',constexpr(a[1]))
            return 'eps'
        if op=='tl.math.rsqrt':
            _require(not kw and len(a)==1 and expr(a[0])=='variance')
            return 'inv'
        _require(not kw and isinstance(node.func,ast.Attribute) and node.func.attr=='to' and len(a)==1)
        kind=expr(node.func.value)
        if ast.unparse(a[0])=='tl.float32':
            return {'x':'x32','weight':'weight32'}[kind]
        _require(kind=='scaled' and isinstance(a[0],ast.Attribute)
                 and a[0].attr=='dtype' and expr(a[0].value)=='weight')
        return 'rounded'

    body=fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
    _require(len(body)<=32)
    for stmt in body:
        if isinstance(stmt,ast.Assign):
            _require(len(stmt.targets)==1)
            key=identifier(stmt.targets[0])
            _require(key not in names and key!='tl')
            result=expr(stmt.value)
            _require(key not in scope or (scope[key]=='scaled' and result=='rounded'))
            if result=='row':
                _require('row' not in scope.values())
            scope[key]=result
        elif isinstance(stmt,ast.If):
            _require(not stmt.orelse and len(stmt.body)==1)
            bind('wide',constexpr(stmt.test))
            child=stmt.body[0]
            _require(isinstance(child,ast.Assign) and len(child.targets)==1)
            var=identifier(child.targets[0])
            _require(scope[var]=='row' and ast.unparse(child.value)==f'{var}.to(tl.int64)')
        elif isinstance(stmt,ast.AugAssign):
            key=identifier(stmt.target)
            v=stmt.value
            _require(key in ptrs and key not in strides and key not in roles.values()
                     and isinstance(stmt.op,ast.Add) and isinstance(v,ast.BinOp)
                     and isinstance(v.op,ast.Mult) and expr(v.left)=='row')
            strides[key]=constexpr(v.right)
        else:
            _require(isinstance(stmt,ast.Expr) and isinstance(stmt.value,ast.Call))
            call=stmt.value
            _require(ast.unparse(call.func)=='tl.store' and len(call.args)==2)
            dest,value=call.args
            operation=expr(value)
            if not call.keywords:
                _require(operation=='inv')
                bind('stats',identifier(dest))
                stores.add('stats')
            else:
                _require(len(call.keywords)==1 and call.keywords[0].arg=='mask'
                         and expr(call.keywords[0].value)=='mask' and operation in ('weighted','offset'))
                bind('out',access(dest))
                offset=operation=='offset'
                stores.add('out')
    _require(stores=={'stats','out'} and set(strides)=={roles[k] for k in ('out','x','stats')})
    for role in ('out','x','stats'):
        bind(role+'_stride',strides[roles[role]])
    _require(all(roles[k] in ptrs for k in ('out','x','weight','stats')))
    unused=meta-set(roles.values())
    _require(len(unused)<=1)
    if unused:
        bind('weight_stride',unused.pop())
    _require(set(roles.values())==set(names))
    return names,tuple(sorted(roles.items())),offset
