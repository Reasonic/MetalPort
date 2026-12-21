"""Check complete CUDA launch expressions. Never execute source during preparation."""
import ast
import re


# Only one read per input and one same-index output. No arbitrary pointer math,
# compiler options, declarations, macros, synchronization or extra statements.
_ID = r"[A-Za-z_][A-Za-z0-9_]*"
_KERNEL = re.compile(rf'''
    \s*extern\s+"C"\s+__global__\s+void\s+(?P<name>{_ID})\s*\(
    \s*const\s+float\s*\*\s*(?P<x>{_ID})\s*,
    \s*const\s+float\s*\*\s*(?P<y>{_ID})\s*,
    \s*float\s*\*\s*(?P<out>{_ID})
    (?:\s*,\s*int\s+(?P<n>{_ID}))?\s*\)\s*\{{
    \s*int\s+(?P<i>{_ID})\s*=\s*
    (?:blockIdx\.x\s*\*\s*blockDim\.x|blockDim\.x\s*\*\s*blockIdx\.x)
    \s*\+\s*threadIdx\.x\s*;
    (?(n)\s*if\s*\(\s*(?P=i)\s*<\s*(?P=n)\s*\)\s*\{{)
    \s*(?P=out)\s*\[\s*(?P=i)\s*\]\s*=\s*
    (?P=x)\s*\[\s*(?P=i)\s*\]\s*(?P<op>[+*-])\s*
    (?P=y)\s*\[\s*(?P=i)\s*\]\s*;
    (?(n)\s*\}})\s*\}}\s*
''',re.VERBOSE|re.ASCII)


def parse(source,name):
    if not isinstance(source,str) or not isinstance(name,str) or len(source)>8192:
        return None
    m = _KERNEL.fullmatch(source)
    if not m or m['name']!=name:
        from .cuda_subset import lower
        return lower(source,name)
    identifiers = [m[key] for key in ('x','y','out','n','i') if m[key] is not None]
    if len(set(identifiers))!=len(identifiers) or set(identifiers).intersection(
            ('blockIdx','blockDim','threadIdx','float','int','void','if','const','extern')):
        return None
    return m['op'],m['n'] is not None


_ENTRY = re.compile(r'extern\s+"C"\s+__global__\s+void\s+('+_ID+r')\s*\(', re.ASCII)


def module_sources(code, options=()):
    """Check all definitions before exposing a single module entry point."""
    if (not isinstance(code,str) or not code.isascii() or len(code)>32768
            or type(options) is not tuple or options not in ((),('--std=c++17',))):
        return None
    entries=list(_ENTRY.finditer(code))
    if not 1<=len(entries)<=8:
        return None
    prefix=code[:entries[0].start()]
    functions={}
    for index,entry in enumerate(entries):
        end=entries[index+1].start() if index+1<len(entries) else len(code)
        source=prefix+code[entry.start():end].strip()
        name=entry[1]
        if name in functions or parse(source,name) is None:
            return None
        functions[name]=source
    return functions


def kernel_options(options,backend):
    return (type(backend) is str and backend=='nvrtc' and type(options) is tuple
            and all(type(v) is str for v in options)
            and options in ((),('--std=c++17',)))


def _source_literals(tree):
    """Discover single-assignment module strings. Never replace runtime values."""
    candidates={s.targets[0].id:(s.targets[0],s.value) for s in tree.body
                if isinstance(s,ast.Assign) and len(s.targets)==1 and isinstance(s.targets[0],ast.Name)
                and isinstance(s.value,ast.Constant) and isinstance(s.value.value,str)}
    for node in ast.walk(tree):
        if isinstance(node,ast.Name) and not isinstance(node.ctx,ast.Load):
            if node.id in candidates and node is not candidates[node.id][0]:
                candidates.pop(node.id)
        elif isinstance(node,ast.alias):
            if node.name=='*':
                return {}
            candidates.pop(node.asname or node.name.split('.')[0],None)
        elif isinstance(node,ast.arg):
            candidates.pop(node.arg,None)
        elif isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.ExceptHandler,
                              ast.MatchAs,ast.MatchStar)):
            candidates.pop(node.name,None)
        elif isinstance(node,ast.MatchMapping):
            candidates.pop(node.rest,None)
    return {key:value for key,(_,value) in candidates.items()}


def _kernel_call(call,literals):
    if not isinstance(call,ast.Call) or len(call.args)>4:
        return False
    args=('code','name','options','backend')
    fields=dict(zip(args,call.args))
    for kw in call.keywords:
        if kw.arg not in args or kw.arg in fields:
            return False
        fields[kw.arg]=kw.value
    code=fields.get('code')
    if isinstance(code,ast.Name):
        fields['code']=literals.get(code.id)
    if not all(isinstance(fields.get(k),ast.Constant) for k in args[:2]):
        return False
    options=fields.get('options',ast.Tuple(elts=[]))
    backend=fields.get('backend',ast.Constant('nvrtc'))
    return (isinstance(options,ast.Tuple) and all(isinstance(x,ast.Constant) for x in options.elts)
            and isinstance(backend,ast.Constant)
            and kernel_options(tuple(x.value for x in options.elts),backend.value)
            and parse(fields['code'].value,fields['name'].value) is not None)


def _module_call(call,literals):
    if not isinstance(call,ast.Call) or call.args:
        return False
    fields={kw.arg:kw.value for kw in call.keywords}
    if len(fields)!=len(call.keywords) or fields.keys()-{'code','options'}:
        return False
    code=fields.get('code')
    if isinstance(code,ast.Name):
        code=literals.get(code.id)
    options=fields.get('options',ast.Tuple(elts=[]))
    if (not isinstance(code,ast.Constant) or not isinstance(options,ast.Tuple)
            or not all(isinstance(x,ast.Constant) for x in options.elts)):
        return False
    return module_sources(code.value,tuple(x.value for x in options.elts)) is not None


def route(tree,plan):
    from ._compiler_state import enabled
    # Support plain imports and bounded optional CuPy guards. Leave modules
    # with unsupported member access on their native path.
    imports = [n for n in tree.body if isinstance(n,ast.Import)
               and len(n.names)==1 and n.names[0].name=='cupy']
    fallback=None
    grouped=False
    if not imports and enabled():
        for block in tree.body:
            if not isinstance(block,ast.Try) or not block.body or len(block.handlers)!=1 or block.finalbody or block.orelse:
                continue
            imp=block.body[0]
            handler=block.handlers[0]
            if not isinstance(imp,ast.Import) or len(imp.names)!=1 or imp.names[0].name!='cupy' or not handler.body:
                continue
            # Optional imports sometimes include the package's own CUDA helpers.
            if not all(isinstance(s,ast.ImportFrom) and s.level and s.module is None
                       for s in block.body[1:]):
                continue
            last=next((s for s in handler.body if isinstance(s,ast.Assign)),None)
            if (isinstance(last,ast.Assign) and len(last.targets)==1 and isinstance(last.targets[0],ast.Name)
                    and last.targets[0].id==(imp.names[0].asname or 'cupy')
                    and isinstance(last.value,ast.Constant) and last.value.value is None):
                grouped=len(block.body)>1
                fallback=last.targets[0]
                imports.append(imp)
    if len(imports)!=1:
        return
    link = imports[0].names[0]
    literals = _source_literals(tree)
    alias = link.asname or 'cupy'
    parent = {c:n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    allowed = {'asarray','array','arange','asnumpy','empty','empty_like','zeros','zeros_like',
               'ones','float32','float16','int32','int64','RawKernel','RawModule','ndarray'}
    if enabled():
        allowed.update(('logical_and','logical_or','logical_not','isfinite','isinf','isnan'))
        allowed.update(('argmax','argmin','broadcast_to','cumsum','matmul','moveaxis','ravel',
                        'repeat','squeeze','stack','swapaxes','tile'))
        allowed.update(('argsort','uint32','uint64','full','full_like','ones_like','clip','pad','expand_dims','transpose',
                        'where','min','max','mean','sum','exp','sqrt','ceil','abs'))
        allowed.update(('from_dlpack','ascontiguousarray','memoize','reshape','concatenate','uint8','int8','bool_'))
    found = grouped
    for n,p in parent.items():
        if isinstance(n,ast.arg) and n.arg==alias:
            return
        if n is fallback or not isinstance(n,ast.Name) or n.id!=alias:
            continue
        if (fallback is not None and isinstance(p,ast.Compare) and p.left is n
                and len(p.ops)==1 and isinstance(p.ops[0],ast.Is)
                and isinstance(p.comparators[0],ast.Constant) and p.comparators[0].value is None
                and isinstance(parent.get(p),ast.If) and isinstance(parent[p].body[0],ast.Raise)):
            found=True
            continue
        if enabled() and isinstance(p,ast.Attribute) and p.attr in ('_util','util'):
            method=parent.get(p)
            if not isinstance(method,ast.Attribute) or method.attr!='memoize':
                return
            found=True
            continue
        if isinstance(p,ast.Attribute) and p.attr=='cuda':
            method=parent[p]
            if not isinstance(method,ast.Attribute):
                return
            if enabled() and method.attr=='runtime':
                lookup=parent.get(method)
                call=parent.get(lookup)
                if not (isinstance(lookup,ast.Attribute) and lookup.attr=='pointerGetAttributes'
                        and isinstance(call,ast.Call) and call.func is lookup
                        and len(call.args)==1 and not call.keywords):
                    return
                found=True
                continue
            if enabled() and method.attr=='Stream' and isinstance(parent[method],ast.Attribute) and parent[method].attr=='null':
                null=parent[method]
                sync=parent[null]
                if not isinstance(sync,ast.Attribute) or sync.attr!='synchronize':
                    return
                call=parent[sync]
                if not isinstance(call,ast.Call) or call.func is not sync or call.args or call.keywords:
                    return
                found=True
                continue
            if enabled() and method.attr in ('ExternalStream','Stream','Event','Device','get_cuda_path','compile_with_cache'):
                call=parent[method]
                if not isinstance(call,ast.Call) or call.func is not method:
                    return
                found=True
                continue
            if method.attr!='get_current_stream':
                return
            call=parent[method]
            if not isinstance(call,ast.Call) or call.func is not method or call.args or call.keywords:
                return
            found=True
            continue
        if not isinstance(p,ast.Attribute) or p.attr not in allowed or not isinstance(p.ctx,ast.Load):
            return
        found=True
        if p.attr=='RawModule':
            call=parent[p]
            if not isinstance(call,ast.Call) or call.func is not p or (not enabled() and not _module_call(call,literals)):
                return
        if p.attr=='RawKernel':
            call=parent[p]
            if not isinstance(call,ast.Call) or call.func is not p or (not enabled() and not _kernel_call(call,literals)):
                return
    if found:
        if enabled():
            from .compiler.cupy_helpers import argument_packers
            argument_packers(tree,plan,alias)
        plan.cupy_alias=alias
        plan.cupy_kernels=set()
        def scope(node):
            while node in parent and not isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.Lambda,ast.ClassDef)):
                node=parent[node]
            return node
        bindings={}
        for node in parent:
            if isinstance(node,ast.Name) and isinstance(node.ctx,ast.Store):
                bindings.setdefault((scope(node),node.id),[]).append(node)
        for call in parent:
            if (isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute)
                    and isinstance(call.func.value,ast.Name) and call.func.value.id==alias
                    and call.func.attr=='RawKernel'):
                assignment=parent[call]
                if (isinstance(assignment,ast.Assign) and len(assignment.targets)==1
                        and isinstance(assignment.targets[0],ast.Name)):
                    key=(scope(call),assignment.targets[0].id)
                    if len(bindings.get(key,()))==1:
                        plan.cupy_kernels.add(key)
        plan.cupy_kernels={node for node in parent if isinstance(node,ast.Name)
                           and (scope(node),node.id) in plan.cupy_kernels}
        plan.cupy=enabled()
        link.name='metalport.cupy_ops'
        link.asname=alias
        plan.note(imports[0],"adapter","CuPy arrays and checked kernel launches")


def resident_call(plan,node):
    """Keep tensor owners at a direct RawKernel launch instead of extracting pointers."""
    if (isinstance(node.func,ast.Name) and node.func.id=='isinstance'
            and len(node.args)==2 and not node.keywords
            and plan.qualified(node.args[1]) in ('torch.cuda.FloatTensor','torch.cuda.HalfTensor',
                                                'torch.cuda.IntTensor','torch.cuda.LongTensor')):
        return plan.helper_call(node,'kernel_isinstance',[node.func,*map(plan.visit,node.args)])
    if plan.qualified(node.func)=='torch.cuda.get_device_name' and not node.args and not node.keywords:
        return plan.helper_call(node,'kernel_device_name',[])
    alias=getattr(plan,"cupy_alias",None)
    if (alias and isinstance(node.func,ast.Attribute) and node.func.attr=="ExternalStream"
            and ast.unparse(node.func.value)==alias+".cuda"):
        candidates=node.args[:1]+[k.value for k in node.keywords if k.arg=="ptr"]
        if len(candidates)==1:
            ptr=candidates[0]
            if (isinstance(ptr,ast.Attribute) and ptr.attr=="cuda_stream"
                    and isinstance(ptr.value,ast.Call) and plan.qualified(ptr.value.func) in
                    ("torch.cuda.current_stream","torch.cuda.default_stream")):
                if node.args:
                    node.args[0]=ptr.value
                else:
                    next(k for k in node.keywords if k.arg=="ptr").value=ptr.value
                return plan.generic_visit(node)
    # A Python launch wrapper may package the queue separately. Carry the
    # actual queue object until the final RawKernel call.
    if (isinstance(node.func,ast.Call) and plan.qualified(node.func.func)=='collections.namedtuple'
            and len(node.func.args)==2 and isinstance(node.func.args[1],ast.Constant)
            and node.func.args[1].value=='ptr' and len(node.args)==1 and not node.keywords):
        ptr=node.args[0]
        if (isinstance(ptr,ast.Attribute) and ptr.attr=='cuda_stream' and isinstance(ptr.value,ast.Call)
                and plan.qualified(ptr.value.func)=='torch.cuda.current_stream'):
            node.args[0]=ptr.value
            return plan.generic_visit(node)
    # Positional RawKernel grid, block and argument tuple. Restrict this to
    # a directly constructed kernel or a single local RawKernel binding.
    if alias and len(node.args)==3 and all(k.arg in ('stream','shared_mem') for k in node.keywords):
        target=node.func
        direct=isinstance(target,ast.Call) and ast.unparse(target.func)==alias+'.RawKernel'
        if (direct or isinstance(target,ast.Name) and target in plan.cupy_kernels):
            params=node.args[2]
            if isinstance(params,(ast.Tuple,ast.List)):
                changed=False
                for i,v in enumerate(params.elts):
                    if (isinstance(v,ast.Call) and not v.args and not v.keywords
                            and isinstance(v.func,ast.Attribute) and v.func.attr=='data_ptr'):
                        params.elts[i]=plan.helper_call(v,'resident_owner',[v.func.value])
                        changed=True
                if changed:
                    node.func=plan.helper_call(target,'checked_raw_kernel',[target])
                return plan.generic_visit(node)
    if node.args or len(node.keywords) not in (3,4):
        return
    kw={k.arg:k.value for k in node.keywords}
    if set(kw) not in ({'args','grid','block'},{'args','grid','block','stream'},{'args','grid','block','shared_mem'}):
        return
    args=kw['args']
    if not isinstance(args,(ast.List,ast.Tuple)) or not args.elts:
        return
    def pointer(x):
        return (isinstance(x,ast.Call) and not x.args and not x.keywords
                and isinstance(x.func,ast.Attribute) and x.func.attr=='data_ptr')
    if not all(map(pointer,args.elts)):
        stream=kw.get('stream')
        if stream is not None and not isinstance(stream,ast.Name):
            if not (isinstance(stream,ast.Call) and isinstance(stream.func,ast.Call)
                    and plan.qualified(stream.func.func)=='collections.namedtuple'
                    and len(stream.func.args)==2 and not stream.func.keywords
                    and isinstance(stream.func.args[1],ast.Constant) and stream.func.args[1].value=='ptr'
                    and len(stream.args)==1 and not stream.keywords):
                return
            ptr=stream.args[0]
            if not (isinstance(ptr,ast.Attribute) and ptr.attr=='cuda_stream'
                    and isinstance(ptr.value,ast.Call) and not ptr.value.args and not ptr.value.keywords
                    and plan.qualified(ptr.value.func)=='torch.cuda.current_stream'):
                return
        if not any(map(pointer,args.elts)):
            return
        # Keep mixed scalar/pointer launches typed across **kwargs forwarding.
        args.elts=[plan.helper_call(x,'resident_owner',[x.func.value]) if pointer(x) else x
                   for x in args.elts]
        return plan.generic_visit(node)
    if 'stream' in kw:
        wrapped=kw['stream']
        if not (isinstance(wrapped,ast.Call) and not wrapped.args and len(wrapped.keywords)==1
                and wrapped.keywords[0].arg=='ptr'):
            return
        ptr=wrapped.keywords[0].value
        if not (isinstance(ptr,ast.Attribute) and ptr.attr=='cuda_stream'
                and isinstance(ptr.value,ast.Call) and not ptr.value.args and not ptr.value.keywords
                and plan.qualified(ptr.value.func)=='torch.cuda.current_stream'):
            return
        # Verify the stream wrapper and queue identity in the live session.
        wrapped.keywords[0].value=ptr.value
    args.elts=[x.func.value for x in args.elts]
    plan.generic_visit(node)
    node.func=plan.helper_call(node.func,'resident_kernel',[node.func])
    plan.note(node,'adapter','Resident tensor arguments for checked CuPy launch')
    return node
