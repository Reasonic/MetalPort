"""Prove an in-place tiled row update with one disjoint scalar load."""
import ast


def plan(fn,tree):
    args=fn.args
    if (len(args.args)!=6 or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg
            or len(args.defaults)>1 or fn.returns or getattr(fn,'type_params',())):
        return None
    names=tuple(arg.arg for arg in args.args)
    reserved={'tl','triton','range'}
    if len(set(names))!=6 or reserved.intersection(names):
        return None
    if [ast.unparse(arg.annotation) if arg.annotation else None for arg in args.args]!=[None]*4+['tl.constexpr']*2:
        return None
    if args.defaults and ast.unparse(args.defaults[0])!='1':
        return None
    body=fn.body[1:] if ast.get_docstring(fn,clean=False) is not None else fn.body
    if len(body)!=4 or not isinstance(body[-1],ast.For):
        return None
    row,advance,scalar,loop=body
    if loop.orelse or len(loop.body)!=4 or not isinstance(loop.target,ast.Name):
        return None
    offset,ptr,load,store=loop.body
    assigns=(row,scalar,offset,ptr,load)
    if not all(isinstance(s,ast.Assign) and len(s.targets)==1 and isinstance(s.targets[0],ast.Name)
               for s in assigns):
        return None
    locals_=[s.targets[0].id for s in assigns]
    i=loop.target.id
    if len(set((*names,*locals_,i)))!=12 or reserved.intersection((*locals_,i)):
        return None
    if any((isinstance(n,ast.Name) and n.id=='range' and not isinstance(n.ctx,ast.Load))
           or (isinstance(n,ast.alias) and (n.asname or n.name.split('.')[0]) in ('range','*'))
           or getattr(n,'name',None)=='range' or getattr(n,'arg',None)=='range' for n in ast.walk(tree)):
        return None
    x,pitch,factor,width,block,col=names
    r,v,off,address,elem=locals_
    mask=f'{off} < {width}'
    if (ast.unparse(row.value) not in ('tl.program_id(0).to(tl.int64)','tl.program_id(0)')
            or ast.unparse(advance)!=f'{x} += {r} * {pitch}'
            or ast.unparse(scalar.value)!=f'tl.load({factor})'
            or ast.unparse(loop.iter) not in (f'range(0, {width}, {block})',f'tl.range(0, {width}, {block})')
            or ast.unparse(offset.value)!=f'{i} + tl.arange(0, {block})'
            or ast.unparse(ptr.value)!=f'{x} + {off}.to(tl.int64) * {col}'
            or ast.unparse(load.value)!=f'tl.load({address}, mask={mask})'):
        return None
    for symbol,op in (('*','mul'),('+','add'),('-','sub')):
        if ast.unparse(store)==f'tl.store({address}, {elem} {symbol} {v}, mask={mask})':
            return names,bool(args.defaults),op
    return None
