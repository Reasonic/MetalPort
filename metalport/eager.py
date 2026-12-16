"""Recognize a single graph capture and replay paired with its exact eager call."""
import ast


def _assign(node):
    if (isinstance(node, ast.Assign) and len(node.targets)==1
            and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Call)):
        return node.targets[0].id, node.value
    return None, None


def _match(fn, plan, rebound):
    params={a.arg for a in (*fn.args.posonlyargs,*fn.args.args,*fn.args.kwonlyargs)}
    stmts=fn.body[int(ast.get_docstring(fn) is not None):]
    if not stmts or not isinstance(stmts[0], ast.If):
        return
    branch=stmts[0]
    guard=branch.test
    negative=isinstance(guard,ast.UnaryOp) and isinstance(guard.op,ast.Not)
    if negative:
        guard=guard.operand
    if not isinstance(guard,ast.Name) or guard.id not in params or (branch.orelse and len(stmts)>1):
        return
    capture,eager=branch.body,branch.orelse or stmts[1:]
    if negative:
        capture,eager=eager,capture
    if (len(capture)!=4 or len(eager)!=1 or not isinstance(eager[0],ast.Return)
            or not isinstance(eager[0].value,ast.Call)):
        return
    graph,ctor=_assign(capture[0])
    ctx,replay,result=capture[1:]
    if (not graph or graph in params or ctor.args or ctor.keywords
            or plan.qualified(ctor.func)!='torch.cuda.CUDAGraph'
            or not isinstance(ctx,ast.With) or len(ctx.items)!=1 or len(ctx.body)!=1
            or ctx.items[0].optional_vars is not None):
        return
    cm=ctx.items[0].context_expr
    if (not isinstance(cm,ast.Call) or plan.qualified(cm.func)!='torch.cuda.graph'
            or len(cm.args)!=1 or cm.keywords or not isinstance(cm.args[0],ast.Name)
            or cm.args[0].id!=graph):
        return
    for f in (ctor.func,cm.func):
        while isinstance(f,ast.Attribute):
            f=f.value
        if not isinstance(f,ast.Name) or f.id in params or f.id in rebound or f.id not in plan.aliases:
            return
    out,call=_assign(ctx.body[0])
    if (not out or out==graph or out in params or not isinstance(result,ast.Return)
            or not isinstance(result.value,ast.Name) or result.value.id!=out
            or not isinstance(replay,ast.Expr) or not isinstance(replay.value,ast.Call)
            or ast.unparse(replay.value)!=graph+'.replay()'
            or ast.dump(call)!=ast.dump(eager[0].value)):
        return
    # A single call on plain parameters. Reject copies, caches, side effects in
    # arguments, nested graph dispatch, timing and unmatched mutable state.
    if (not isinstance(call.func,ast.Name) or call.func.id not in params
            or any(k.arg is None for k in call.keywords)
            or any(isinstance(n,ast.Name) and (n.id not in params or n.id==guard.id) for n in ast.walk(call))
            or any(not isinstance(a,(ast.Constant,ast.Name)) for a in [*call.args,*(k.value for k in call.keywords)])):
        return
    return branch,guard,negative


def route(tree, plan):
    rebound={n.id for n in ast.walk(tree) if isinstance(n,ast.Name) and isinstance(n.ctx,(ast.Store,ast.Del))}
    rebound.update(n.name for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.ClassDef)))
    rebound.update(n.arg for n in ast.walk(tree) if isinstance(n,ast.arg))
    for fn in ast.walk(tree):
        if not isinstance(fn,ast.FunctionDef):
            continue
        matched=_match(fn,plan,rebound)
        if matched:
            branch,guard,negative=matched
            test=plan.helper_call(guard,'single_replay_option',[guard])
            if negative:
                branch.test.operand=test
            else:
                branch.test=test
            plan.note(fn,'adapter','Use the matching eager call for a single graph replay')
