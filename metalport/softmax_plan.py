"""Prove stable row softmax from a restricted dataflow, without executing source."""
import ast


def _check(value):
    if not value:
        raise ValueError


def plan(fn):
    if not any(isinstance(x, ast.Attribute) and x.attr == "exp" for x in ast.walk(fn)):
        return None
    try:
        return _parse(fn)
    except (ValueError, KeyError, IndexError):
        return None


def _parse(fn):
    args = fn.args
    names = tuple(a.arg for a in args.args)
    _check(not (args.posonlyargs or args.defaults or args.vararg or args.kwonlyargs or args.kwarg))
    _check(len(set(names)) == len(names) and len(names) in (6,7))
    reserved = {"tl","triton","float","range"}
    _check(not reserved.intersection(names) and all(a.annotation is None for a in args.args[:-1]))
    _check(args.args[-1].annotation and ast.unparse(args.args[-1].annotation) == "tl.constexpr")
    lengths = len(names)==7
    env = dict(zip(names, ["X","Y"] + (["L"] if lengths else []) + ["SX","SY","N","B"]))
    body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
    loops = [i for i,stmt in enumerate(body) if isinstance(stmt,ast.For)]
    _check(len(loops) in (0,3))
    # Only these edges may occur in the graph, even for unused temporaries.
    # Same-program intermediates are scoped to each loop iteration.
    limit = "length" if lengths else "causal"
    edges = {
        "R * SX":"dx", "SX * R":"dx", "R * SY":"dy", "SY * R":"dy",
        "X + dx":"src", "Y + dy":"dst", "src + C":"read", "dst + C":"write",
        "tl.arange(0, B)":"lanes" if loops else "C", "base + lanes":"C", "lanes + base":"C",
        "C < N":"valid", "C < length":"active", "C < causal":"active",
        "L + R":"length_ptr","tl.load(length_ptr)":"length_raw",
        "tl.minimum(length_raw, N)":"length","R + 1":"next_row","tl.minimum(next_row, N)":"causal",
        "tl.program_id(0)":"R","tl.program_id(axis=0)":"R",
        "-float('inf')":"neg_inf","0.0":"zero",
        "tl.load(read, mask=valid, other=-float('inf'))":"raw",
        "tl.load(read, mask=active, other=-float('inf'))":"masked",
        "raw.to(tl.float32)":"x", "masked.to(tl.float32)":"xm",
        "tl.max(x, axis=0)":"max","tl.max(xm, axis=0)":"max",
        "tl.max(x, 0)":"max","tl.max(xm, 0)":"max",
        "tl.maximum(peak, max)":"peak_update","tl.maximum(max, peak)":"peak_update",
        "tl.exp(delta)":"exp","tl.sum(exp, axis=0)":"sum","tl.sum(exp, 0)":"sum",
        "tl.where(active, prob, 0.0)":"masked_prob","tl.where(valid, prob, 0.0)":"dense_prob",
        "total + sum":"total_update",
    }
    if loops:
        edges.update({"x - peak":"delta","xm - peak":"delta","exp / total":"prob"})
    else:
        edges.update({"x - max":"delta","xm - max":"delta","exp / sum":"prob"})
    masks = set()
    limits = set()

    def expr(node, scope):
        if isinstance(node, ast.Name):
            return scope[node.id]
        # Normalize leaves only. No evaluation, algebraic reordering or source imports.
        class Rename(ast.NodeTransformer):
            def visit_Name(self, n):
                return ast.Name(n.id if n.id in reserved else scope[n.id],ast.Load())
        from copy import deepcopy
        tree = Rename().visit(deepcopy(node))

        def collapse(n):
            if isinstance(n,ast.Name):
                return n.id
            key = ast.unparse(n)
            if key not in edges:
                # Collapse supported subexpressions such as an inline pointer or reduction.
                for field,child in ast.iter_fields(n):
                    if isinstance(child,ast.expr) and not isinstance(child,(ast.Name,ast.Constant,ast.Attribute)):
                        setattr(n,field,ast.Name(collapse(child),ast.Load()))
                    elif isinstance(child,ast.Attribute) and child.attr=='to' and not isinstance(child.value,ast.Name):
                        child.value=ast.Name(collapse(child.value),ast.Load())
                    elif isinstance(child,list):
                        for i,c in enumerate(child):
                            if isinstance(c,ast.keyword):
                                if c.arg=='mask':
                                    c.value=ast.Name(collapse(c.value),ast.Load())
                            elif isinstance(c,ast.expr) and not isinstance(c,(ast.Name,ast.Constant,ast.Attribute)):
                                child[i]=ast.Name(collapse(c),ast.Load())
                key = ast.unparse(n)
            result = edges[key]
            if result in ('raw','masked'):
                masks.add(result)
            if result in ('length','causal'):
                limits.add(result)
            return result
        return collapse(tree)

    def assign(stmt,scope):
        _check(isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0],ast.Name))
        var = stmt.targets[0].id
        _check(var not in scope and var not in reserved)
        scope[var] = expr(stmt.value,scope)

    def store(stmt,scope):
        _check(isinstance(stmt,ast.Expr) and isinstance(stmt.value,ast.Call))
        call = stmt.value
        _check(ast.unparse(call.func)=='tl.store' and len(call.args)==2 and len(call.keywords)==1)
        _check(call.keywords[0].arg=='mask' and expr(call.keywords[0].value,scope)=='valid')
        _check(expr(call.args[0],scope)=='write')
        output = expr(call.args[1],scope)
        if masks=={'raw'}:
            _check(not lengths and output in ('prob','dense_prob'))
            return 'dense'
        _check(masks=={'masked'} and limits=={limit} and output=='masked_prob')
        return limit

    if not loops:
        for stmt in body[:-1]:
            assign(stmt,env)
        return names,store(body[-1],env),False
    start = 0
    for stage,index in enumerate(loops):
        for stmt in body[start:index]:
            assign(stmt,env)
        loop = body[index]
        _check(not loop.orelse and isinstance(loop.target,ast.Name) and
               loop.target.id not in env and loop.target.id not in reserved)
        _check(isinstance(loop.iter,ast.Call) and ast.unparse(loop.iter.func) in ('range','tl.range')
               and not loop.iter.keywords and len(loop.iter.args)==3)
        low,width,tile = loop.iter.args
        _check(ast.unparse(low)=='0' and expr(width,env)=='N' and expr(tile,env)=='B')
        local = dict(env)
        local[loop.target.id]='base'
        last = loop.body[-1]
        if stage < 2:
            _check(isinstance(last,(ast.Assign,ast.AugAssign)))
            if isinstance(last,ast.Assign):
                _check(len(last.targets)==1)
                target = last.targets[0]
            else:
                _check(stage==1 and isinstance(last.op,ast.Add))
                target = last.target
            _check(isinstance(target,ast.Name) and env[target.id]==('neg_inf','zero')[stage])
            local[target.id]=('peak','total')[stage]
        for stmt in loop.body[:-1]:
            assign(stmt,local)
        if stage==2:
            _check(index==len(body)-1)
            return names,store(last,local),True
        expected = 'sum' if isinstance(last,ast.AugAssign) else ('peak_update','total_update')[stage]
        _check(expr(last.value,local)==expected)
        env[target.id]=local[target.id]
        start=index+1
