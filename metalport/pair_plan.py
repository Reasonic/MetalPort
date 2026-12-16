"""Check two interleaved in-place head arrays and a shared table of FP32 pairs."""
import ast


def plan(fn):
    args=fn.args
    if len(args.args)!=15 or not any(isinstance(n,ast.Call) and ast.unparse(n.func)=='tl.split'
                                     for n in ast.walk(fn)):
        return None

    def check(ok):
        if not ok:
            raise ValueError("Invalid interleaved head transform")

    check(not (args.defaults or args.kwonlyargs or args.vararg or args.kwarg or args.posonlyargs))
    names=tuple(a.arg for a in args.args)
    check(len(set(names))==len(names) and 'tl' not in names)
    for i,a in enumerate(args.args):
        check(a.annotation is None if i<11 else a.annotation and ast.unparse(a.annotation)=='tl.constexpr')
    q,k,t,qr,kr,qh,kh,tr,n,b,scale,d,h,g,block=names
    bound=set(names)|{'tl'}

    def fresh(node):
        check(isinstance(node,ast.Name) and node.id not in bound)
        bound.add(node.id)
        return node.id

    def matches(node,text):
        check(ast.dump(node)==ast.dump(ast.parse(text,mode='eval').body))

    def assign(stmt,text=None):
        check(isinstance(stmt,ast.Assign) and len(stmt.targets)==1)
        if text is not None:
            matches(stmt.value,text)
        return fresh(stmt.targets[0])

    body=fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
    check(len(body)==10)
    row=assign(body[0],'tl.program_id(0).to(tl.int64)')
    head=assign(body[1],'tl.program_id(1)')
    batch=assign(body[2],f'{row}//{n}')
    pos=assign(body[3],f'{row}%{n}')
    guard=body[4]
    check(isinstance(guard,ast.If) and not guard.orelse and len(guard.body)==1
          and isinstance(guard.body[0],ast.Return) and guard.body[0].value is None)
    matches(guard.test,f'{batch}>={b} or {pos}>={n}')
    base=assign(body[5],f'{batch}*{n}+{pos}')
    left=assign(body[6],f'{q}+{base}*{qr}')
    right=assign(body[7],f'{k}+{base}*{kr}')
    table=assign(body[8],f'{pos}*{tr}')
    loop=body[9]
    check(isinstance(loop,ast.For) and not loop.orelse and len(loop.body)==8)
    matches(loop.iter,f'tl.static_range(0,{d},{block})')
    begin=fresh(loop.target)
    statements=loop.body
    col=assign(statements[0],f'{begin}+tl.arange(0,{block})')
    mask=assign(statements[1],f'{col}<{d}')
    offset=assign(statements[2],f'{col}[:,None]*2+tl.arange(0,2)[None,:]')
    coeff=assign(statements[3],f'tl.load({t}+{table}+{offset},mask={mask}[:,None],other=0.0)')
    split=statements[4]
    check(isinstance(split,ast.Assign) and len(split.targets)==1
          and isinstance(split.targets[0],ast.Tuple) and len(split.targets[0].elts)==2)
    matches(split.value,f'tl.split({coeff})')
    u,v=map(fresh,split.targets[0].elts)
    check(ast.dump(statements[5])==ast.dump(ast.parse(f'{v}={v}*{scale}').body[0]))

    def branch(node,count,start,stride):
        check(isinstance(node,ast.If) and not node.orelse and len(node.body)==7)
        matches(node.test,f'{head}<{count}')
        seq=node.body
        ptr=assign(seq[0],f'{start}+{head}*{stride}')
        indices=[f'{ptr}+{col}*2',f'{ptr}+{col}*2+1']
        data=[assign(seq[i+1],f'tl.load({address},mask={mask},other=0.0)') for i,address in enumerate(indices)]
        def operand(node,options):
            check(isinstance(node,ast.Name) and node.id in options)
            return options.index(node.id)
        outputs={}
        for stmt in seq[3:5]:
            key=assign(stmt)
            call=stmt.value
            check(isinstance(call,ast.Call) and not call.keywords and len(call.args)==3)
            matches(call.func,'tl.math.fma')
            a,c,tail=call.args
            negate=isinstance(tail,ast.UnaryOp) and isinstance(tail.op,ast.USub)
            if negate:
                tail=tail.operand
            check(isinstance(tail,ast.BinOp) and isinstance(tail.op,ast.Mult))
            outputs[key]=(operand(a,data),operand(c,(u,v)),operand(tail.left,data),operand(tail.right,(u,v)),negate)
        values=[]
        for addr,stmt in zip(indices,seq[5:]):
            check(isinstance(stmt,ast.Expr) and isinstance(stmt.value,ast.Call) and len(stmt.value.args)==2)
            value=stmt.value.args[1]
            check(isinstance(value,ast.Name) and value.id in outputs)
            matches(stmt.value,f'tl.store({addr},{value.id},mask={mask})')
            values.append(outputs[value.id])
        return tuple(values)

    return names,branch(statements[6],h,left,qh),branch(statements[7],g,right,kh)


def section_plan(fn):
    """Recover table selections, tile addresses and both branches of a split transform."""
    args=fn.args
    if (len(args.args)!=16 or len(args.defaults)!=1
            or not any(isinstance(node,ast.If) for node in fn.body)):
        return None

    def check(ok):
        if not ok:
            raise ValueError("Unproven sectioned pair program")

    check(not (args.kwonlyargs or args.vararg or args.kwarg or args.posonlyargs))
    names=tuple(a.arg for a in args.args)
    check(len(set(names))==16 and 'tl' not in names and isinstance(args.defaults[0],ast.Constant)
          and args.defaults[0].value is False)
    for i,a in enumerate(args.args):
        check(a.annotation is None if i<5 else a.annotation and ast.unparse(a.annotation)=='tl.constexpr')
    q,k,c,s,n,b,h,g,d,ph,pg,pd,one,two,tile,reverse=names
    body=fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
    check(len(body)==36 and isinstance(body[-1],ast.If))
    definitions={}
    bound=set(names)|{'tl'}

    def code(expr):
        return ast.dump(expr)

    def parse(text):
        return code(ast.parse(text,mode='eval').body)

    def key(stmt):
        check(isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0],ast.Name))
        return stmt.targets[0].id

    # Independent loads and index calculations can be permuted. Verify each
    # use follows its definition before retrieving roles by expression.
    for i,stmt in enumerate(body[:-1]):
        target=key(stmt)
        check(all(not isinstance(node,ast.Name) or node.id in bound for node in ast.walk(stmt.value)))
        check(target not in bound or (target in (q,k) and i in (1,2)))
        bound.add(target)
        expr=code(stmt.value)
        check(expr not in definitions)
        definitions[expr]=target

    def take(text):
        result=definitions.pop(parse(text),None)
        check(result is not None)
        return result

    row=take('tl.program_id(0).to(tl.int64)')
    for ptr,count in ((q,h),(k,g)):
        check(take(f'{ptr}+{row}*({count}*{d})')==ptr)
    a=take(one)
    z=take(f'{a}+{two}')
    axis=take(f'tl.arange(0,{pd}//2)')
    masks=(take(f'{axis}<{a}'),take(f'({a}<={axis})&({axis}<{z})'),
           take(f'({z}<={axis})&({axis}<{d}//2)'))
    coeff=[]
    for pointer in (c,s):
        offsets=[take(f'{pointer}+{row}*{d}')]
        for _ in range(2):
            offsets.append(take(f'{offsets[-1]}+{b}*{n}*{d}'))
        lanes=[take(f'tl.load({p}+{axis},mask={mask},other=0)') for p,mask in zip(offsets,masks)]
        coeff.append(take('+'.join(lanes)))
    stores={}
    for ptr,count,padded in ((q,h,ph),(k,g,pg)):
        head=f'tl.arange(0,{padded})[:,None]'
        col=f'tl.arange(0,{pd}//2)[None,:]'
        index=take(f'{head}*{d}+{col}')
        mask=take(f'({head}<{count})&({col}<{d}//2)')
        slots=((index,mask),(take(f'{index}+{d}//2'),take(mask)))
        x,y=[take(f'tl.load({ptr}+{o},mask={m},other=0).to({coeff[1]}.dtype)') for o,m in slots]
        for half,((offset,active),u,v) in enumerate(zip(slots,(x,y),(y,x))):
            stores[(ptr,half)]=(f'{ptr}+{offset}',active,f'{u}*{coeff[0]}',f'{v}*{coeff[1]}')
    check(not definitions)
    branch=body[-1]
    check(code(branch.test)==parse('not '+reverse))

    def signs(statements):
        check(len(statements)==8)
        scope=bound.copy()
        selected={}
        for assignment,store in zip(statements[::2],statements[1::2]):
            target=key(assignment)
            check(target not in scope and isinstance(store,ast.Expr))
            scope.add(target)
            for slot,(addr,mask,main,other) in stores.items():
                if code(store.value)!=parse(f'tl.store({addr},{target},mask={mask})'):
                    continue
                check(slot not in selected)
                value=code(assignment.value)
                check(value in (parse(main+'+'+other),parse(main+'-'+other)))
                selected[slot]=value==parse(main+'-'+other)
        check(len(selected)==4)
        return tuple(selected[k] for k in stores)

    return names,signs(branch.body),signs(branch.orelse)
