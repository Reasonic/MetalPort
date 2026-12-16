"""Checked register and loop representation for row-wise Triton reductions.

Each pointer is followed by a row pitch. Matrix addresses consist of that
pointer, its own pitch times the program id, and a proved column expression.
No code from a kernel is evaluated during planning.
"""
import ast


def _check(ok):
    if not ok:
        raise ValueError("unsupported row program")


def plan(fn,tree):
    try:
        return _parse(fn,tree)
    except (ValueError,KeyError,IndexError,AttributeError,TypeError,RecursionError):
        return None


def _parse(fn,tree):
    a=fn.args
    names=tuple(n.arg for n in a.args)
    reserved={'tl','triton','range','float'}
    _check(len(names) in (6,8,10) and len(set(names))==len(names) and not reserved.intersection(names)
           and not (a.defaults or a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg or fn.returns)
           and all(x.annotation is None for x in a.args[:-1]) and a.args[-1].annotation
           and ast.unparse(a.args[-1].annotation)=='tl.constexpr')
    _check(not any((isinstance(n,ast.Name) and n.id in ('range','float') and not isinstance(n.ctx,ast.Load))
                   or (isinstance(n,ast.alias) and (n.asname or n.name.split('.')[0]) in ('range','float','*'))
                   or getattr(n,'name',None) in ('range','float') for n in ast.walk(tree)))
    width,block=names[-2:]
    ptrs=names[:-2:2]
    pitches=names[1:-2:2]
    body=fn.body[1:] if ast.get_docstring(fn,clean=False) is not None else fn.body
    _check(4<=len(body)<=36 and sum(1 for _ in ast.walk(fn))<700)

    def binding(stmt):
        _check(isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0],ast.Name))
        key=stmt.targets[0].id
        _check(key not in names and key not in reserved)
        return key

    row,lanes=map(binding,body[:2])
    _check(row!=lanes and ast.unparse(body[0].value)=='tl.program_id(0).to(tl.int64)'
           and ast.unparse(body[1].value)==f'tl.arange(0, {block})')
    reads=set()
    # Only a cast immediately on the load proves that no intervening
    # operation depends on the storage type's arithmetic precision.
    widened=set()
    full_precision=set()
    stores=[]
    barriers=[]
    reductions=[]
    operators={ast.Add:'add',ast.Sub:'sub',ast.Mult:'mul',ast.Div:'div',ast.Gt:'gt',ast.Eq:'eq',ast.Lt:'lt'}

    def address(node,kw,env,columns,write):
        _check(isinstance(node,ast.BinOp) and isinstance(node.op,ast.Add)
               and isinstance(node.right,ast.Name) and isinstance(node.left,ast.BinOp)
               and isinstance(node.left.left,ast.Name))
        slot=ptrs.index(node.left.left.id)
        _check(ast.unparse(node.left)==f'{ptrs[slot]} + {row} * {pitches[slot]}')
        hint=kw.pop('cache_modifier',None)
        if hint is not None:
            _check(isinstance(hint,ast.Constant) and hint.value in (('.cs','.wb') if write else ('.ca','.cg')))
        key=node.right.id
        if key==columns:
            mask=kw.pop('mask')
            _check(isinstance(mask,ast.Name) and env[mask.id]=='mask')
            return slot,None
        _check(key in env and env[key]=='introw' and not kw)
        return slot,key

    # Every value carries a shape role. Row scalars broadcast across columns.
    def value(node,env,columns,depth=0):
        _check(depth<18)
        def parse(child):
            return value(child,env,columns,depth+1)
        if isinstance(node,ast.Name):
            if node.id==columns:
                return 'index',('column',)
            if node.id==width:
                return 'introw',('width',)
            return env[node.id],('get',node.id)
        if isinstance(node,ast.Constant):
            _check(type(node.value) in (int,float) and abs(node.value)<=1e8)
            return ('row' if type(node.value) is float else 'introw'),('constant',node.value)
        if ast.unparse(node) in ("float('-inf')","-float('inf')"):
            return 'row',('constant',-float('inf'))
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):
            kind,v=parse(node.operand)
            _check(kind in ('tile','row'))
            return kind,('neg',v)
        if isinstance(node,(ast.BinOp,ast.Compare)):
            if isinstance(node,ast.Compare):
                _check(len(node.ops)==len(node.comparators)==1)
                op,right=node.ops[0],node.comparators[0]
            else:
                op,right=node.op,node.right
            if ast.unparse(node)==f'{columns} < {width}':
                return 'mask',('mask',)
            l,x=parse(node.left)
            r,y=parse(right)
            symbol=operators[type(op)]
            if symbol in ('gt','eq','lt'):
                _check(l in ('row','tile','introw','index') and r in ('row','tile','introw','index'))
                return ('pred' if {l,r}.intersection(('tile','index')) else 'flag'),(symbol,x,y)
            _check(l in ('row','tile') and r in ('row','tile'))
            return ('tile' if 'tile' in (l,r) else 'row'),(symbol,x,y)
        _check(isinstance(node,ast.Call) and all(k.arg for k in node.keywords))
        kw={k.arg:k.value for k in node.keywords}
        _check(len(kw)==len(node.keywords))
        name=ast.unparse(node.func)
        args=node.args
        if name=='tl.load':
            _check(len(args)==1)
            slot,key=address(args[0],kw,env,columns,False)
            reads.add(slot)
            if node not in widened:
                full_precision.add(slot)
            if key is not None:
                return 'row',('gather',slot,key)
            other=kw.pop('other')
            _check(not kw and ast.unparse(other) in ('0.0','0',"-float('inf')","float('-inf')"))
            return 'tile',('load',slot,0. if isinstance(other,ast.Constant) else -float('inf'))
        if isinstance(node.func,ast.Attribute) and node.func.attr=='to':
            _check(not kw and len(args)==1 and ast.unparse(args[0])=='tl.float32')
            widened.add(node.func.value)
            role,expr=parse(node.func.value)
            _check(role in ('tile','row'))
            return role,expr
        if name in ('tl.sum','tl.max','tl.min','tl.argmax'):
            _check(len(args)==1 and (not kw or (set(kw)=={'axis'} and ast.unparse(kw['axis'])=='0')))
            role,expr=parse(args[0])
            _check(role in ('tile','index') and (role=='tile' or name=='tl.min'))
            reductions.append(name)
            return ('introw' if role=='index' or name=='tl.argmax' else 'row'),(name[3:],expr)
        _check(not kw)
        if name in ('tl.exp','tl.log','tl.sqrt','tl.rsqrt') and len(args)==1:
            role,v=parse(args[0])
            _check(role in ('tile','row'))
            return role,(name[3:],v)
        if name in ('tl.maximum','tl.minimum') and len(args)==2:
            (l,x),(r,y)=map(parse,args)
            _check(l==r and l in ('tile','row'))
            return l,(name[3:],x,y)
        _check(name=='tl.where' and len(args)==3)
        (pred,test),(l,x),(r,y)=map(parse,args)
        _check(pred in ('mask','pred','flag'))
        if l in ('introw','index') and r in ('introw','index'):
            role='index' if 'index' in (l,r) or pred!='flag' else 'introw'
        else:
            _check(l in ('tile','row') and r in ('tile','row'))
            role='tile' if 'tile' in (l,r) or pred!='flag' else 'row'
        return role,('where',test,x,y)

    def compile_body(stmts,env,columns,loop=None):
        instructions=[]
        for i,s in enumerate(stmts):
            if isinstance(s,ast.For):
                _check(loop is None and not s.orelse and isinstance(s.target,ast.Name))
                counter=s.target.id
                _check(counter not in reserved.union(names,env,(row,lanes))
                       and ast.unparse(s.iter) in (f'range(0, {width}, {block})',f'tl.range(0, {width}, {block})'))
                idx=binding(s.body[0])
                _check(idx not in (counter,lanes,row) and idx not in env
                       and ast.unparse(s.body[0].value) in (f'{counter} + {lanes}',f'{lanes} + {counter}'))
                inner=dict(env)
                inner_program=compile_body(s.body[1:],inner,idx,counter)
                _check(all(inner[k]==v and v in ('row','introw') for k,v in env.items()))
                instructions.append(('loop',inner_program,tuple(env)))
            elif isinstance(s,ast.Expr):
                call=s.value
                if ast.unparse(call)=='tl.debug_barrier()':
                    _check(loop is None and stores and not barriers and i==len(stmts)-2)
                    barriers.append(i)
                    instructions.append(('barrier',))
                    continue
                _check(isinstance(call,ast.Call) and ast.unparse(call.func)=='tl.store' and len(call.args)==2)
                kw={k.arg:k.value for k in call.keywords}
                _check(len(kw)==len(call.keywords))
                slot,key=address(call.args[0],kw,env,columns,True)
                kind,expr=value(call.args[1],env,columns)
                _check(not kw and i==len(stmts)-1)
                if key is None:
                    _check(not stores and not barriers and kind=='tile')
                else:
                    _check(barriers and loop is None and stores==[slot] and kind=='row')
                stores.append(slot)
                instructions.append(('store',key,expr))
            else:
                if isinstance(s,ast.AugAssign):
                    _check(isinstance(s.op,ast.Add) and isinstance(s.target,ast.Name)
                           and env[s.target.id]=='row')
                    key=s.target.id
                    rhs=ast.BinOp(s.target,ast.Add(),s.value)
                else:
                    key=binding(s)
                    rhs=s.value
                _check(key not in (row,lanes,columns,loop))
                kind,expr=value(rhs,env,columns)
                _check(key not in env or env[key]==kind)
                env[key]=kind
                instructions.append(('set',key,expr))
        return tuple(instructions)

    program=compile_body(body[2:],{},lanes)
    _check(reductions and stores and len(stores)==1+len(barriers) and stores[0] not in reads
           and reads|set(stores)==set(range(len(ptrs))))
    return names,program,stores[0],tuple(sorted(full_precision))
