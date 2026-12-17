"""Prove a narrow Triton indexing pattern before replacing it with tensor operations.

No Torch imports or evaluation of user expressions during preparation. All vector
loads cover the same active lanes. Stores are per lane or per reduced program.
"""
import ast
import math

from .matrix_plan import plan as matrix_plan
from .row_program import plan as row_program
from .strided_plan import plan as strided_plan
from .pair_plan import plan as pair_plan,section_plan
from .rms_plan import plan as rms_plan
from .softmax_plan import plan as softmax_plan


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def translate(fn, *, fp16=False, enabled=(), rows=False, helpers=(), loop_bound=None, math_names=()):
    args = fn.args
    require(not (args.posonlyargs or args.kwonlyargs or args.defaults or args.vararg or args.kwarg),
            "expected required positional parameters")
    names = tuple(a.arg for a in args.args)
    require(len(set(names)) == len(names), "duplicate parameters")
    constants = set()
    loop_stops = set()
    env = {}
    for arg in args.args:
        if arg.annotation:
            require(ast.unparse(arg.annotation) == "tl.constexpr", "unknown annotation")
            constants.add(arg.arg)
        env[arg.arg] = ("meta" if arg.annotation else "arg", arg.arg)
    steps = []
    guards = []
    lengths = set()
    inputs = set()
    ranks = []
    fills = []
    tiled = False
    strides = {}
    uniforms = set()
    dimensions = set()
    packed = set()

    def emit(op, *values):
        nonlocal tiled
        if op == "load":
            rank = 1
        elif op in ("sum", "max", "min", "cumsum"):
            tiled = True
            rank = ranks[values[0][1]]
            axis = values[1]
            require(rank and (axis is None or 0 <= axis < rank), "invalid reduction axis")
            if op != "cumsum":
                rank = 0 if axis is None else rank-1
        elif op == "reshape":
            tiled = True
            rank = len(values[1])
        elif op in ("cast","scale"):
            rank = ranks[values[0][1]]
        else:
            rank = max((ranks[v] for kind,v in values if kind!="scalar"), default=0)
        steps.append((op, *values))
        ranks.append(rank)
        return ("tensor", len(steps)-1)

    def memory(node, store=False):
        require(len(node.args) == (2 if store else 1), "expected explicit keyword mask")
        kw = {k.arg:k.value for k in node.keywords}
        require(len(kw) == len(node.keywords) and "mask" in kw and
                set(kw) <= ({"mask"} if store else {"mask","other"}), "unknown memory options")
        if not store:
            other = kw.get("other")
            if other is None:
                fills.append(None)
            elif ast.unparse(other) in ("-float('inf')", "float('inf')"):
                fills.append(-math.inf if isinstance(other, ast.UnaryOp) else math.inf)
            else:
                require(expr(other) == ("scalar", 0), "unsupported mask fill")
                fills.append(0)
        addr, mask = expr(node.args[0]), expr(kw["mask"])
        require(addr[0] == "address" and mask[0] == "mask" and addr[2] == mask[1],
                "expected matching linear addresses and bounds")
        if rows:
            require(len(mask)==4 and len(addr) in (4,5) and addr[3]==mask[3],"inconsistent column tiling")
            dimensions.add(addr[3])
            if len(addr)==5:
                require(addr[4]==mask[2],"packed row offset must equal the masked width")
                packed.add(addr[1])
                # A Python parameter cannot contain '#'. Use a separate IR
                # name for the second half so stores can be staged together.
                return addr[1]+'#', mask[1], mask[2]
        return addr[1], mask[1], mask[2]

    def expr(node):
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            require(abs(node.value) <= 3.4e38, "invalid scalar")
            return ("scalar", node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            x = expr(node.operand)
            if x[0] == "scalar":
                return ("scalar", -x[1])
            if x[0] == "tensor":
                return emit("neg", x)
        if isinstance(node, ast.BinOp):
            a, b = expr(node.left), expr(node.right)
            types = a[0], b[0]
            if rows and isinstance(node.op,ast.Mult):
                if types==("scalar","scalar") and float in (type(a[1]),type(b[1])):
                    product=a[1]*b[1]
                    require(abs(product)<=3.4e38,"out-of-range row coefficient")
                    return ("scalar",product)
                if types==("column_id","meta"):
                    return ("column_start",b[1])
                if types in (("tensor","uniform"),("uniform","tensor")):
                    value,scale=(a,b) if types[0]=="tensor" else (b,a)
                    return emit("scale",value,scale[1])
            if isinstance(node.op, ast.Mult) and types == ("pid","meta"):
                return ("start", b[1])
            if isinstance(node.op, ast.Add):
                if rows and types==("column_start","range") and a[1]==b[1]:
                    return ("columns",b[1])
                if rows and types==("rowptr","meta"):
                    return ("second",a[1],b[1])
                if rows and types[0]=="second" and types[1] in ("range","columns"):
                    return ("address",a[1],b[1],types[1],a[2])
                if rows and types[0]=="rowptr" and types[1] in ("range","columns"):
                    return ("address",a[1],b[1],types[1])
                if rows:
                    require(types not in (("arg","offset"),("offset","arg")), "mixed vector and row addressing")
                if types in (("start","range"),("range","start")) and a[1] == b[1]:
                    return ("offset", a[1])
                if types == ("arg","offset"):
                    return ("address", a[1], b[1])
                if types == ("offset","arg"):
                    return ("address", b[1], a[1])
            op = {ast.Add:"add", ast.Sub:"sub", ast.Mult:"mul", ast.Div:"div"}.get(type(node.op))
            if op and "tensor" in types and set(types) <= {"scalar","tensor"}:
                return emit(op, a, b)
        if isinstance(node, ast.Compare) and len(node.ops)==1:
            a, b = expr(node.left), expr(node.comparators[0])
            if rows and a[0] in ("range","columns") and b[0] in ("meta","arg") and isinstance(node.ops[0],ast.Lt):
                return ("mask",a[1],b[1],a[0])
            if not rows and a[0]=="offset" and b[0]=="arg" and isinstance(node.ops[0], ast.Lt):
                return ("mask", a[1], b[1])
            op = {ast.Gt:"gt", ast.GtE:"ge", ast.Lt:"lt", ast.LtE:"le", ast.Eq:"eq", ast.NotEq:"ne"}.get(type(node.ops[0]))
            if op and a[0]=="tensor" and b[0] in ("tensor","scalar"):
                result = emit(op, a, b)
                return ("predicate", result[1])
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name == "tl.where" and len(node.args) == 3 and not node.keywords:
                pred, yes, no = map(expr, node.args)
                require(pred[0] == "predicate" and {yes[0], no[0]} <= {"tensor", "scalar"}
                        and "tensor" in (yes[0],no[0]), "expected lane predicate and tensor branches")
                return emit("where", pred, yes, no)
            if name in ("tl.maximum","tl.minimum") and len(node.args) == 2 and not node.keywords:
                a, b = map(expr, node.args)
                require(a[0] == "tensor" and b[0] in ("tensor","scalar"), "invalid min/max operands")
                return emit(name[3:], a, b)
            if name == "tl.load":
                spec = memory(node)
                inputs.add(spec)
                return emit("load", spec[0], fills[-1])
            if name == "tl.reshape" and len(node.args)==2 and not node.keywords:
                val, dims = node.args
                require(isinstance(dims, ast.Tuple) and 1 <= len(dims.elts) <= 2,
                        "expected one or two static tile dimensions")
                shape = []
                for size in dims.elts:
                    require(isinstance(size, ast.Constant) and type(size.value) is int
                            and 0 < size.value <= 2**20 and not size.value & (size.value-1),
                            "expected positive power-of-two tile dimensions")
                    shape.append(size.value)
                ref = expr(val)
                require(ref[0]=="tensor", "expected tensor reshape")
                return emit("reshape", ref, tuple(shape))
            if name in ("tl.sum", "tl.max", "tl.min", "tl.cumsum"):
                require(1 <= len(node.args) <= 2 and len(node.args)+len(node.keywords) <= 2
                        and all(k.arg == "axis" for k in node.keywords), "invalid reduction options")
                axis = node.args[1] if len(node.args)==2 else node.keywords[0].value if node.keywords else None
                if axis is not None:
                    require(isinstance(axis,ast.Constant) and type(axis.value) is int, "expected integer axis")
                    axis = axis.value
                val = expr(node.args[0])
                require(val[0]=="tensor" and (name!="tl.cumsum" or axis is not None),
                        "expected a tensor and an explicit scan axis")
                return emit(name[3:], val, axis)
            if ast.unparse(node) in ("tl.program_id(0)", "tl.program_id(axis=0)"):
                return ("pid",)
            if rows and ast.unparse(node) in ("tl.program_id(1)", "tl.program_id(axis=1)"):
                return ("column_id",)
            if name == "tl.arange" and len(node.args)==2 and not node.keywords:
                lo, hi = map(expr, node.args)
                if lo == ("scalar",0) and type(lo[1]) is int and hi[0]=="meta":
                    return ("range", hi[1])
            if len(node.args)==1 and not node.keywords:
                arg = node.args[0]
                if rows and (name in math_names or name=="tl.math.tanh"):
                    value=expr(arg)
                    require(value[0]=="tensor" and name not in env,"invalid unary math operand")
                    return emit("tanh",value)
                if rows and name in helpers:
                    value=expr(arg)
                    require(value[0]=="tensor" and name not in env,"invalid device helper")
                    return emit("mul",value,emit("sigmoid",value))
                if isinstance(node.func, ast.Attribute) and node.func.attr in ("to","cast"):
                    x = expr(node.func.value)
                    if rows and x[0]=="arg" and ast.unparse(arg)=="tl.float32":
                        uniforms.add(x[1])
                        return ("uniform",x[1])
                    if x[0] in ("pid","range") and ast.unparse(arg)=="tl.int64":
                        # All launch offsets are bounded to the nonnegative int32 range.
                        return x
                    require(x[0]=="tensor", "only data casts")
                    cast = {"tl.float32":"float", "tl.float16":"half", "tl.bfloat16":"bfloat16"}
                    if ast.unparse(arg) in cast:
                        return emit(cast[ast.unparse(arg)], x)
                    if isinstance(arg, ast.Attribute) and arg.attr=="dtype":
                        ref = expr(arg.value)
                        require(ref[0]=="tensor", "invalid dtype reference")
                        return emit("cast", x, ref)
                if name == "tl.math.rsqrt":
                    x = expr(arg)
                    if x[0]=="tensor":
                        return emit("rsqrt", x)
                    require(x[0]=="scalar" and x[1]>0, "expected positive literal")
                    return ("scalar", 1/math.sqrt(x[1]))
                unary = {"tl.sin":"sin", "tl.cos":"cos", "tl.sigmoid":"sigmoid", "tl.exp":"exp", "tl.math.erf":"erf",
                         "tl.abs":"abs", "tl.sqrt":"sqrt", "tl.log":"log", "tl.exp2":"exp2", "tl.log2":"log2"}
                # Equivalent unary operations exported through tl.math.
                unary.update({"tl.math."+op:op for op in (
                    "ceil","floor","sin","cos","exp","exp2","sqrt","log","log2","abs")})
                # Equivalent unary operations exported through tl.math.
                unary.update({"tl.math."+op:op for op in (
                    "ceil","floor","sin","cos","exp","exp2","sqrt","log","log2","abs")})
                # Equivalent unary operations exported through tl.math.
                unary.update({"tl.math."+op:op for op in (
                    "ceil","floor","sin","cos","exp","exp2","sqrt","log","log2","abs")})
                if name in unary:
                    x = expr(arg)
                    require(x[0]=="tensor", "expected tensor operand")
                    return emit(unary[name], x)
        raise ValueError(f"unsupported expression on line {node.lineno}")

    def static_loop(stmt):
        """Unroll a bounded range of register-only tensor assignments."""
        call=stmt.iter
        require(not rows and not stmt.orelse and isinstance(stmt.target,ast.Name)
                and isinstance(call,ast.Call) and ast.unparse(call.func)=="tl.static_range"
                and not call.keywords and 1<=len(call.args)<=3, "expected a static vector loop")
        var=stmt.target.id
        require(var not in env and var not in ("tl","triton") and var not in helpers,
                "shadowed induction variable")
        bounds=[]
        for position,node in enumerate(call.args):
            if loop_bound is not None and isinstance(node,ast.Name):
                require(position==min(1,len(call.args)-1) and node.id==loop_bound[0]
                        and env.get(node.id)==("meta",node.id),"expected a constexpr loop stop")
                loop_stops.add(node.id)
                bounds.append(loop_bound[1])
                continue
            sign=1
            if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):
                sign=-1
                node=node.operand
            require(isinstance(node,ast.Constant) and type(node.value) is int and node.value<=2**20,
                    "expected bounded literal loop arguments")
            bounds.append(sign*node.value)
        require(len(bounds)<3 or bounds[2]!=0,"zero loop stride")
        iterations=range(*bounds)
        require(1<=len(iterations)<=16 and 1<=len(stmt.body)<=8,"unsupported static loop size")
        def assignment(child):
            if isinstance(child,ast.AugAssign) and isinstance(child.op,(ast.Add,ast.Sub,ast.Mult)):
                target=child.target
                value=ast.copy_location(ast.BinOp(target,child.op,child.value),child)
            else:
                require(isinstance(child,ast.Assign) and len(child.targets)==1,
                        "expected straight-line loop assignments")
                target=child.targets[0]
                value=child.value
            require(isinstance(target,ast.Name) and target.id!=var and target.id not in names
                    and target.id not in ("tl","triton") and target.id not in helpers,
                    "invalid loop assignment")
            require(all(not isinstance(n,ast.Call) or ast.unparse(n.func) not in
                        ("tl.load","tl.store","tl.program_id","tl.arange") for n in ast.walk(value)),
                    "loop memory operations are unsupported")
            return target.id,value

        def predicate(test):
            if loop_bound is not None and isinstance(test,ast.Name):
                require(test.id in constants and test.id!=loop_bound[0],"expected a distinct constexpr flag")
                if test.id not in guards:
                    guards.append(test.id)
                return lambda i:test.id in enabled
            require(isinstance(test,ast.Compare) and len(test.ops)==1,
                    "expected a static induction comparison")
            left=test.left
            mod=None
            if isinstance(left,ast.BinOp) and isinstance(left.op,ast.Mod):
                divisor=left.right
                require(isinstance(divisor,ast.Constant) and type(divisor.value) is int
                        and 1<=divisor.value<=2**20 and min(iterations)>=0,
                        "expected nonnegative induction and a positive modulus")
                mod=divisor.value
                left=left.left
            rhs=test.comparators[0]
            require(isinstance(left,ast.Name) and left.id==var and isinstance(rhs,ast.Constant)
                    and type(rhs.value) is int and 0<=rhs.value<=2**20,
                    "expected induction compared with a literal")
            import operator
            op={ast.Eq:operator.eq,ast.NotEq:operator.ne,ast.Lt:operator.lt,ast.LtE:operator.le,
                ast.Gt:operator.gt,ast.GtE:operator.ge}.get(type(test.ops[0]))
            require(op is not None,"unsupported induction comparison")
            return lambda i:op(i if mod is None else i%mod,rhs.value)

        # Inspect both arms, even if a branch is never taken. Only the
        # selected arm emits register updates in the unrolled plan.
        schedule=[[] for _ in iterations]
        for child in stmt.body:
            if isinstance(child,ast.If):
                choose=predicate(child.test)
                require(len(child.body)+len(child.orelse)<=8,"oversized static branch")
                yes=list(map(assignment,child.body))
                no=list(map(assignment,child.orelse))
                for i,updates in zip(iterations,schedule):
                    updates.extend(yes if choose(i) else no)
            else:
                update=assignment(child)
                for updates in schedule:
                    updates.append(update)
        for i,updates in zip(iterations,schedule):
            env[var]=("scalar",i)
            for key,value in updates:
                previous=env.get(key)
                result=expr(value)
                require(result[0]=="tensor" and ranks[result[1]]==1 and
                        (previous is None or (previous[0]=="tensor" and ranks[previous[1]]==1)),
                        "expected lane-local tensor updates")
                require(not tiled and len(steps)<=128,"static loop exceeds vector plan limits")
                env[key]=result
        del env[var]

    def assign(stmt):
        if isinstance(stmt,ast.For):
            static_loop(stmt)
            return
        if rows and isinstance(stmt,ast.AugAssign):
            value=stmt.value
            require(isinstance(stmt.op,ast.Add) and isinstance(stmt.target,ast.Name)
                    and expr(stmt.target)==("arg",stmt.target.id)
                    and isinstance(value,ast.BinOp) and isinstance(value.op,ast.Mult)
                    and expr(value.left)==("pid",) and expr(value.right)[0]=="arg",
                    "expected one program index times one row stride")
            name=stmt.target.id
            strides[name]=expr(value.right)[1]
            env[name]=("rowptr",name)
            return
        if rows:
            require(not isinstance(stmt,ast.If),"conditional row pointer updates are unsupported")
        if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Compare) and stmt.orelse:
            test = stmt.test
            require(len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)
                    and ast.unparse(test.comparators[0]) == "tl.float16"
                    and any(ast.unparse(test.left) == f"{src}.dtype.element_ty"
                            for src, _, _ in inputs), "unsupported dtype condition")
            for child in (stmt.body if fp16 else stmt.orelse):
                assign(child)
            return
        if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Name) and stmt.orelse:
            # Only the specialized branch enters this plan. Launch checks the chosen variant.
            name = stmt.test.id
            require(name in constants, "data-dependent control flow")
            if name not in guards:
                guards.append(name)
            for branch in (stmt.body if name in enabled else stmt.orelse):
                assign(branch)
            return
        require(isinstance(stmt, ast.Assign) and len(stmt.targets)==1 and
                isinstance(stmt.targets[0],ast.Name), "only straight-line assignments")
        name = stmt.targets[0].id
        if (name in names and isinstance(stmt.value,ast.Call) and not stmt.value.keywords
                and ast.unparse(stmt.value.func)=="tl.cast" and len(stmt.value.args)==2
                and ast.unparse(stmt.value.args[0])==name and ast.unparse(stmt.value.args[1])=="tl.int64"):
            lengths.add(name)
            return
        require(name not in names and name != "tl", "shadowed parameter or language")
        env[name] = expr(stmt.value)

    require("tl" not in names, "language binding shadowed")
    stores = []
    body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
    # Specialize a terminal, uniform early exit. The chosen statements still
    # pass the same checks for pointer roles, coverage and trailing stores.
    # Do not erase a per-lane condition or a return inside a loop.
    if not rows and loop_bound is None:
        for i,stmt in enumerate(body):
            if not (isinstance(stmt,ast.If) and not stmt.orelse and stmt.body
                    and isinstance(stmt.body[-1],ast.Return)):
                continue
            test=stmt.test
            negate=isinstance(test,ast.UnaryOp) and isinstance(test.op,ast.Not)
            if negate:
                test=test.operand
            require(isinstance(test,ast.Name) and test.id in constants
                    and stmt.body[-1].value is None and i+1<len(body)
                    and len(stmt.body)>1, "expected a terminal constexpr return")
            guards.append(test.id)
            selected=stmt.body[:-1] if (test.id in enabled)!=negate else body[i+1:]
            body=body[:i]+selected
            break
    for stmt in body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and ast.unparse(stmt.value.func)=="tl.store":
            stores.append(stmt.value)
        else:
            require(not stores, "stores must be trailing")
            assign(stmt)
    require(stores, "expected at least one final store")
    outputs = []
    destinations = set()
    for store in stores:
        if destinations:
            require(not any(isinstance(n, ast.Call) and ast.unparse(n.func)=="tl.load"
                            for n in ast.walk(store)), "reads after stores are unsupported")
        require(len(store.args) == 2, "expected address and value")
        result = expr(store.args[1])
        scalar_store = not store.keywords
        if scalar_store:
            addr = store.args[0]
            require(isinstance(addr, ast.BinOp) and isinstance(addr.op, ast.Add)
                    and expr(addr.left)[0] == "arg" and expr(addr.right) == ("pid",)
                    and result[0] == "tensor" and ranks[result[1]] == 0 and inputs,
                    "expected one reduced result per program")
            dest = expr(addr.left)[1]
            _, block, length = next(iter(inputs))
        else:
            dest, block, length = memory(store, store=True)
        require(result[0]=="tensor" and inputs and all(s[1:]==(block,length) for s in inputs),
                "all loads and stores must cover the same lanes")
        require(ranks[result[1]] <= 1, "flatten tiles before storing")
        require(dest not in destinations and dest != length, "duplicate or ambiguous output")
        destinations.add(dest)
        outputs.append((dest, result[1], scalar_store))
    require(not tiled or None not in fills, "reduction needs explicit masked load fill")
    sources = tuple(sorted({s[0] for s in inputs}))
    if rows:
        pointers={k.removesuffix('#') for k in set(sources)|destinations}
        for keys in (set(sources),destinations):
            require(all((k in keys)==(k+'#' in keys) for k in packed),
                    "packed rows require both halves for each access direction")
        roles=(pointers,set(strides.values()),uniforms,{length,block})
        require(not tiled and not lengths and all(not o[2] for o in outputs)
                and length!=block and constants in ({length,block},{block})
                and set(strides)==pointers and len(dimensions)==1
                and set(names)==set.union(*roles) and sum(map(len,roles))==len(names)
                and 'num_warps' not in names, "invalid row pointwise roles")
        return (names,sources,block,length,tuple(strides.items()),tuple(steps),tuple(outputs),
                tuple(sorted(uniforms)),"columns" in dimensions,tuple(sorted(packed)))
    require(lengths <= {length}, "only the validated length may be widened")
    if loop_bound is not None:
        key,stop=loop_bound
        require(type(stop) is int and 1<=stop<=16 and loop_stops=={key} and key not in (block,length)
                and key not in guards and not tiled,"ambiguous loop stop or unsupported control flow")
        require(key not in sources and key not in destinations,"loop stop cannot be a pointer")
    require(length not in sources and constants=={block,*guards,*loop_stops} and block not in guards and
            set(names)=={*sources,*destinations,length,*constants},
            "ambiguous argument roles")
    require(not tiled or not destinations.intersection(sources), "in-place reductions are unsupported")
    return names, sources, block, length, tuple(guards), tuple(steps), tuple(outputs), tiled


def _row_loop(fn,tree):
    """Collapse a tiled row loop only when its iterations share no values."""
    import copy
    loop=fn.body[-1]
    require(isinstance(loop,ast.For) and not loop.orelse and isinstance(loop.target,ast.Name)
            and isinstance(loop.iter,ast.Call) and ast.unparse(loop.iter.func) in ('range','tl.range')
            and 1<=len(loop.iter.args)<=3 and not loop.iter.keywords,"expected a final row range")
    require(not any((isinstance(n,ast.Name) and n.id=='range' and not isinstance(n.ctx,ast.Load))
                    or (isinstance(n,ast.alias) and (n.asname or n.name.split('.')[0]) in ('range','*'))
                    or getattr(n,'name',None)=='range' or getattr(n,'arg',None)=='range'
                    for n in ast.walk(tree)),"shadowed range")
    bounds=loop.iter.args
    tiled=len(bounds)!=3
    if tiled:
        count=bounds[-1]
        require((len(bounds)==1 or ast.unparse(bounds[0])=='0') and isinstance(count,ast.Call)
                and ast.unparse(count.func)=='tl.cdiv' and len(count.args)==2 and not count.keywords,
                "expected the exact tile count")
        width,block=count.args
    else:
        zero,width,block=bounds
        require(ast.unparse(zero)=='0',"expected zero initial offset")
    require(isinstance(width,ast.Name) and isinstance(block,ast.Name),"expected named width and block")
    width,block=width.id,block.id
    args=fn.args.args
    names=tuple(a.arg for a in args)
    index=loop.target.id
    require(len(set(names))==len(names) and index not in names and index not in ('tl','range')
            and not {'tl','triton','range','num_warps'}.intersection(names),"ambiguous loop names")
    # A row pointer prefix may finish with a redundant initialization of
    # the exact same lane and mask expressions as the start of the loop.
    prefix=fn.body[:-1]
    require(len(loop.body)>=4 and prefix,"empty row loop")
    def target(node):
        require(isinstance(node,ast.Assign) and len(node.targets)==1
                and isinstance(node.targets[0],ast.Name),"expected a lane assignment")
        return node.targets[0].id
    off,mask=map(target,loop.body[:2])
    require(off!=mask and {off,mask}.isdisjoint((*names,index,'tl','range')),"ambiguous offset names")
    lanes=f"tl.arange(0, {block})"
    address=loop.body[0].value
    require(isinstance(address,ast.BinOp) and isinstance(address.op,ast.Add),"expected a tile plus lanes")
    left,right=address.left,address.right
    if ast.unparse(left)==lanes:
        left,right=right,left
    starts=(f"{index} * {block}",f"{block} * {index}") if tiled else (index,)
    require(ast.unparse(left) in starts and ast.unparse(right)==lanes
            and ast.unparse(loop.body[1].value)==f"{off} < {width}","unproved loop coverage")
    require(all(n is loop.target or any(t is n for t in ast.walk(left))
                for n in ast.walk(fn) if isinstance(n,ast.Name) and n.id==index),
            "loop control reused as data")
    if len(prefix)>2 and ast.unparse(prefix[-2])==f"{off} = {lanes}" and ast.unparse(prefix[-1])==ast.unparse(loop.body[1]):
        prefix=prefix[:-2]
    require(prefix and target(prefix[0]) not in (off,mask,index)
            and ast.unparse(prefix[0].value) in ('tl.program_id(0)','tl.program_id(0).to(tl.int64)')
            and all(isinstance(s,ast.AugAssign) for s in prefix[1:]),"unproved row prefix")
    guards=[s for s in loop.body if isinstance(s,ast.If)]
    require(len(guards)<=1,"expected at most one uniform branch")
    key=arg=branch=None
    if guards:
        branch=guards[0]
        test=branch.test
        negated=isinstance(test,ast.UnaryOp) and isinstance(test.op,ast.Not)
        flag=test.operand if negated else test
        require(isinstance(flag,ast.Name) and flag.id in names and flag.id not in (width,block)
                and len(branch.body)==len(branch.orelse)==1 and target(branch.body[0])==target(branch.orelse[0]),
                "expected two assignments controlled by a constexpr flag")
        key=flag.id
        arg=args[names.index(key)]
        require(arg.annotation and ast.unparse(arg.annotation)=='tl.constexpr'
                and all(n is flag for n in ast.walk(fn) if isinstance(n,ast.Name) and n.id==key),
                "flag reused as data")
    defaults=fn.args.defaults
    require(not defaults or (len(defaults)==1 and key==names[-1] and isinstance(defaults[0],ast.Constant)
            and type(defaults[0].value) is bool),"unsupported row defaults")
    plans=[]
    for enabled in ((False,True) if branch else (False,)):
        rewritten=copy.copy(fn)
        rewritten.args=copy.copy(fn.args)
        rewritten.args.args=[a for a in args if a is not arg]
        rewritten.args.defaults=[]
        start=copy.copy(loop.body[0])
        start.value=right
        if branch:
            arm=branch.body[0] if enabled!=negated else branch.orelse[0]
        rewritten.body=prefix+[start]+[arm if s is branch else s for s in loop.body[1:]]
        # Translate each arm from an empty environment. The row prefix
        # defines only pointer offsets, so a loop-carried read cannot bind.
        spec=translate(rewritten,rows=True)
        require(spec[2:4]==(block,width) and not any(spec[7:]) and len(spec[6])==1
                and spec[6][0][0] not in spec[1],"unsupported loop layout")
        plans.append(spec)
    require(plans[0][:5]==plans[-1][:5] and plans[0][6][0][0]==plans[-1][6][0][0],
            "inconsistent row loop roles")
    return names,key,defaults[0].value if defaults else None,tuple(plans)


def _counted_plan(fn):
    """Prove each allowed constexpr stop separately, with one consistent memory contract."""
    loops=[stmt for stmt in fn.body if isinstance(stmt,ast.For)]
    if len(loops)!=1:
        return None
    call=loops[0].iter
    if (not isinstance(call,ast.Call) or ast.unparse(call.func)!='tl.static_range'
            or not 1<=len(call.args)<=3):
        return None
    stop=call.args[min(1,len(call.args)-1)]
    if not isinstance(stop,ast.Name):
        return None
    key=stop.id
    require(any(arg.arg==key and arg.annotation and ast.unparse(arg.annotation)=='tl.constexpr'
                for arg in fn.args.args),"loop stop must be constexpr")
    require(sum(isinstance(node,ast.Name) and node.id==key for node in ast.walk(fn))==1,
            "loop stop must have a single role")
    # Preserve lexical order for encoding launch flags. Only direct siblings
    # and register-only loop branches can participate in the product table.
    flags=[]
    for stmt in fn.body:
        for child in (stmt.body if stmt is loops[0] else [stmt]):
            if not isinstance(child,ast.If):
                continue
            if stmt is loops[0] and isinstance(child.test,ast.Compare):
                continue
            require(isinstance(child.test,ast.Name) and child.test.id!=key
                    and not any(isinstance(x,(ast.For,ast.If)) and x is not child
                                for x in ast.walk(child)), "unsupported counted branch")
            if child.test.id not in flags:
                flags.append(child.test.id)
    require(len(flags)<=2,"too many counted branch combinations")
    table=[]
    contract=None
    for value in range(1,17):
        variants=[]
        for bits in range(1<<len(flags)):
            enabled={k for i,k in enumerate(flags) if bits & (1<<i)}
            try:
                spec=translate(fn,enabled=enabled,loop_bound=(key,value))
            except ValueError:
                # Never substitute another specialization for an invalid one.
                variants.append(None)
                continue
            require(spec[4]==tuple(flags),"ambiguous counted branch order")
            roles=spec[:5],tuple((name,scalar) for name,_,scalar in spec[-2])
            require(contract is None or contract==roles,"loop-dependent memory contract")
            contract=roles
            variants.append(spec)
        table.append(tuple(variants))
    require(contract is not None,"no supported constexpr loop stops")
    return key,tuple(table)


def _device_helpers(tree):
    """Recognize a pure single-argument sigmoid product by syntax, never its name."""
    helpers=set()
    for f in tree.body:
        if (not isinstance(f,ast.FunctionDef) or len(f.body)!=1 or len(f.args.args)!=1
                or [ast.unparse(d) for d in f.decorator_list]!=["triton.jit"]
                or f.args.defaults or f.args.kwonlyargs or f.args.posonlyargs or f.args.kwarg
                or f.args.vararg or f.args.args[0].annotation or f.returns):
            continue
        x=f.args.args[0].arg
        if (x!="tl" and f.name not in ("tl","triton")
                and ast.unparse(f.body[0])==f"return {x} * tl.sigmoid({x})"):
            helpers.add(f.name)
    return helpers


def _autotuned(fn,decorator):
    """Accept finite literal configuration lists for block-invariant vector arithmetic."""
    require(not decorator.args and len(decorator.keywords)==2,"expected a config list and tuning key")
    opts={kw.arg:kw.value for kw in decorator.keywords}
    require(set(opts)=={'configs','key'} and isinstance(opts['configs'],ast.List)
            and 1<=len(opts['configs'].elts)<=8,"unsupported tuning options")
    spec=translate(fn)
    names,sources,block,length,guards,steps,outputs,reduction=spec
    require(not guards and not reduction and len(outputs)==1 and outputs[0][0] not in sources
            and len(sources)<=8 and len(steps)<=32
            and all(step[0] in ('load','add','mul','sub','float') for step in steps)
            and not any(isinstance(t,(ast.For,ast.If)) for t in ast.walk(fn)),
            "expected a separate output and block-invariant arithmetic")
    key=opts['key']
    require(isinstance(key,ast.List) and len(key.elts)==1 and isinstance(key.elts[0],ast.Constant)
            and key.elts[0].value==length,"expected length as the tuning key")
    widths=[]
    for config in opts['configs'].elts:
        require(isinstance(config,ast.Call) and ast.unparse(config.func)=='triton.Config'
                and len(config.args)==1 and isinstance(config.args[0],ast.Dict),"expected a literal config")
        mapping=config.args[0]
        require(len(mapping.keys)==1 and isinstance(mapping.keys[0],ast.Constant)
                and mapping.keys[0].value==block and isinstance(mapping.values[0],ast.Constant),
                "only the block parameter can change")
        width=mapping.values[0].value
        require(type(width) is int and width in (32,64,128,256,512) and width not in widths,
                "expected distinct bounded group sizes")
        require(len(config.keywords)<=1 and all(kw.arg=='num_warps' and isinstance(kw.value,ast.Constant)
                and type(kw.value.value) is int and kw.value.value*32==width for kw in config.keywords),
                "only one warp per 32 elements is supported")
        widths.append(width)
    return spec,tuple(widths)


def route(tree, plan):
    """Route complete simple modules only. Preserve optional imports in mixed modules."""
    imports = [n for n in tree.body if isinstance(n, ast.Import)]
    jit = [n for n in imports if ast.unparse(n)=="import triton"]
    lang = [n for n in imports if ast.unparse(n)=="import triton.language as tl"]
    if len(jit)!=1 or len(lang)!=1:
        return
    kernels = {}
    # Erase a math import only if every reference is a direct call in a
    # kernel we translate. Host and conditional imports keep their semantics.
    math_imports=[n for n in tree.body if isinstance(n,ast.ImportFrom) and not n.level
                  and n.module in ("triton.language.math","triton.language.extra.libdevice",
                                   "triton.language.extra.cuda.libdevice")
                  and len(n.names)==1 and n.names[0].name=="tanh"]
    math_names=set()
    if math_imports:
        entry=math_imports[0]
        alias=entry.names[0]
        key=alias.asname or alias.name
        if len(math_imports)!=1 or key in ("tl","triton") or any(
                (isinstance(n,ast.alias) and n is not alias and (n.asname or n.name.split('.')[0])==key)
                or (isinstance(n,ast.arg) and n.arg==key)
                or (isinstance(n,ast.Name) and n.id==key and not isinstance(n.ctx,ast.Load))
                or getattr(n,'name',None)==key and not isinstance(n,ast.alias)
                or isinstance(n,(ast.MatchAs,ast.MatchStar,ast.MatchMapping,ast.Global,ast.Nonlocal))
                for n in ast.walk(tree)):
            plan.note(entry,"review","Ambiguous Triton math binding")
            return
        math_names.add(key)
    helpers=_device_helpers(tree)
    if helpers:
        for n in ast.walk(tree):
            if ((isinstance(n,ast.Name) and not isinstance(n.ctx,ast.Load) and n.id in helpers)
                    or (isinstance(n,ast.arg) and n.arg in helpers)
                    or (isinstance(n,ast.alias) and (n.asname or n.name.split('.')[0]) in helpers)):
                return
        for key in helpers:
            if sum(getattr(n,'name',None)==key for n in ast.walk(tree))!=1:
                return
    for n in tree.body:
        if not isinstance(n,ast.FunctionDef):
            continue
        decorators=n.decorator_list
        auto=(len(decorators)==2 and isinstance(decorators[0],ast.Call)
              and ast.unparse(decorators[0].func)=='triton.autotune')
        if (len(decorators)==1 or auto) and ast.unparse(decorators[-1])=='triton.jit':
            try:
                if auto:
                    kernels[n]=("Autotuned",_autotuned(n,decorators[0]),"checked vector autotuning")
                elif n.name in helpers:
                    kernels[n]=("DeviceOnly", (), "inline sigmoid product")
                elif kind := _TILES.get(structure(n)):
                    kernels[n] = ("Tile", (kind, tuple(a.arg for a in n.args.args)), kind)
                elif update := strided_plan(n,tree):
                    kernels[n] = ("StridedUpdate",update,"in-place tiled scalar update")
                elif paired := pair_plan(n):
                    kernels[n] = ("PairRows",paired,"interleaved head-pair arithmetic")
                elif sections := section_plan(n):
                    kernels[n] = ("SectionPairs",sections,"masked sectioned pair arithmetic")
                elif normalization := rms_plan(n):
                    kernels[n] = ("RowRMS", normalization, "masked row RMS normalization")
                elif rows := softmax_plan(n):
                    kernels[n] = ("RowSoftmax", rows, "stable row softmax")
                elif program := row_program(n,tree):
                    kernels[n] = ("RowProgram",program,"checked row reductions and loop-carried registers")
                elif matrix := matrix_plan(n):
                    kernels[n] = ("Matrix", matrix, "masked matrix product")
                elif any(isinstance(stmt,ast.AugAssign) for stmt in n.body):
                    if isinstance(n.body[-1],ast.For):
                        kernels[n] = ("RowLoop", _row_loop(n,tree), "masked tiled row loop")
                    else:
                        kernels[n] = ("RowPointwise", translate(n,rows=True,helpers=helpers,math_names=math_names), "masked row pointwise")
                elif counted := _counted_plan(n):
                    kernels[n] = ("CountedKernel", counted, "bounded constexpr vector loop")
                else:
                    spec = translate(n)
                    guards = spec[4]
                    mixed = any(isinstance(t,ast.If) and isinstance(t.test,ast.Compare) for t in ast.walk(n))
                    def roles(s):
                        return s[:5],s[-1],tuple((o,scalar) for o,_,scalar in s[-2])
                    variants = []
                    # Bound specialization work. Preserve the checked false path when
                    # an alternative uses unsupported control flow or pointer math.
                    for bits in range(1 << len(guards) if len(guards)<=3 else 1):
                        enabled = {k for i,k in enumerate(guards) if bits & (1<<i)}
                        try:
                            regular = translate(n,enabled=enabled) if bits else spec
                            half = translate(n,fp16=True,enabled=enabled) if mixed else None
                            require(roles(regular)==roles(spec) and (half is None or roles(half)==roles(spec)),
                                    "branch-dependent buffer roles")
                            variants.append((regular,half))
                        except ValueError:
                            if not bits:
                                raise
                            variants.append(None)
                    label = "masked block reduction" if spec[-1] else "masked pointwise tensor operations"
                    kernels[n] = ("Kernel", tuple(variants), label)
            except ValueError as exc:
                plan.note(n,"review",f"Triton {n.name}: {exc}")
                return
    if not kernels and not any(isinstance(n,ast.Attribute) and ast.unparse(n)=='triton.next_power_of_2'
                               for n in ast.walk(tree)):
        return
    for stmt in tree.body:
        if stmt in (jit[0],lang[0]):
            continue
        if isinstance(stmt, (ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)) and stmt.name in ("tl","triton"):
            return
        if stmt in kernels:
            continue
        cdiv = {n.value for n in ast.walk(stmt) if isinstance(n,ast.Attribute) and n.attr in ("cdiv","next_power_of_2")
                and isinstance(n.ctx,ast.Load)}
        for n in ast.walk(stmt):
            if (isinstance(n,ast.Name) and n.id in {"triton","tl"} and not
                    (n.id=="triton" and n in cdiv)):
                plan.note(n,"review","Additional Triton bindings or APIs")
                return
            if isinstance(n,ast.alias) and (n.asname or n.name.split(".")[0]) in ("triton","tl","*"):
                return
    if math_imports:
        calls={n.func for fn in kernels if kernels[fn][0]=="RowPointwise"
               for n in ast.walk(fn) if isinstance(n,ast.Call)}
        uses={n for n in ast.walk(tree) if isinstance(n,ast.Name) and n.id in math_names}
        if not uses or not uses<=calls:
            plan.note(entry,"review","Triton math function escapes the checked row kernels")
            return
        tree.body.remove(entry)
    if any(factory=="RowProgram" for factory,_,_ in kernels.values()):
        for entry in tree.body:
            if (isinstance(entry,ast.ImportFrom) and entry.level==0 and entry.module=="liger_kernel.ops.utils"
                    and all(alias.name in ("calculate_settings","ensure_contiguous") for alias in entry.names)):
                entry.module="metalport.row_runtime"
                plan.note(entry,"adapter","Triton row launch helpers")
    jit[0].names = [ast.alias("metalport.vector", "triton")]
    if not kernels:
        plan.note(jit[0],"adapter","Triton host integer helpers")
    tree.body.remove(lang[0])
    for fn, (factory, spec, label) in kernels.items():
        call = ast.Call(ast.Attribute(ast.Name("triton",ast.Load()),factory,ast.Load()),
                        [ast.Constant(spec)], [])
        tree.body[tree.body.index(fn)] = ast.copy_location(ast.Assign([ast.Name(fn.name,ast.Store())],call),fn)
        plan.note(fn,"adapter",f"Triton {fn.name} -> {label}")


def structure(fn):
    """Canonicalize local bindings only. Keep constants, globals, strides and masks exact."""
    from copy import deepcopy
    from hashlib import sha256

    tree = deepcopy(fn)
    tree.name = "_"
    if ast.get_docstring(tree) is not None:
        tree.body.pop(0)
    names = {}

    def bind(name):
        return names.setdefault(name, f"local_{len(names)}")

    for arg in tree.args.args:
        arg.arg = bind(arg.arg)
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            bind(n.id)
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            n.id = names.get(n.id, "global_"+n.id)
    return sha256(ast.unparse(tree).encode()).hexdigest()


# Reviewed host-independent tile programs. Keep all indexing and loop arithmetic
# in the key. These are intentionally narrower than the vector expression grammar.
_TILES = {
    "e2254937ea1c25877c250f468054ddba317eacdb26380054f483daf80da72117": "grouped_matmul",
    "9742b375faa97dc7024412329fe917c3626909a7785e4f9db0a994f281912eb3": "row_softmax",
}
