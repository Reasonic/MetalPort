"""Prove tensor wrappers and launch arguments before generating any Metal."""
from math import isfinite, prod
from types import SimpleNamespace
import re
import torch
from .cuda_subset import lower
from .runtime import Unsupported,record

_ID=r'[a-zA-Z][a-zA-Z0-9_]*'
_TOKEN=re.compile(r'[a-zA-Z_][a-zA-Z_0-9]*|[0-9]+|::|<<<|>>>|"[a-zA-Z][a-zA-Z0-9_]*"|[^\s]',re.ASCII)
_HEADER=re.compile(r'\s*#include[ \t]+<torch/extension\.h>[ \t]*\r?\n',re.ASCII)
_CUDA_HEADER=re.compile(r'\s*#include[ \t]+<cuda_runtime\.h>[ \t]*\r?\n',re.ASCII)


def require(ok):
    if not ok:
        raise Unsupported("Unrecognized tensor binding, CUDA program or launch layout")


class Tokens:
    def __init__(self,text):
        self.tokens=_TOKEN.findall(text)[::-1]

    def take(self):
        require(self.tokens)
        return self.tokens.pop()

    def accept(self,word):
        if self.tokens and self.tokens[-1]==word:
            self.tokens.pop()
            return True
        return False

    def word(self):
        v=self.take()
        require(re.fullmatch(_ID,v) and v not in {'auto','torch','int','float','void','return','const','constexpr','sizeof'})
        return v

    def expect(self,*words):
        for word in words:
            require(self.take()==word)

    def signature(self,*,vector=False):
        if vector:
            self.expect('std','::','vector','<')
        self.expect('torch','::','Tensor')
        if vector:
            self.expect('>')
        name=self.word()
        self.expect('(')
        args=[]
        while True:
            scalar=self.accept('float')
            if not scalar:
                self.expect('torch','::','Tensor')
            args.append((self.word(),'scalar' if scalar else 'read'))
            sep=self.take()
            if sep==')':
                break
            require(sep==',' and len(args)<8)
        require(any(kind=='read' for _,kind in args))
        require(len({key for key,_ in args}|{name})==len(args)+1)
        return name,args

    def output(self):
        if self.accept('torch'):
            self.expect('::','Tensor')
        else:
            self.expect('auto')
        out=self.word()
        self.expect('=','torch','::')
        return out


def _compact(host,src,kernel,block,taken):
    """Prove that both the allocation and grid equal ceil(numel / tile)."""
    def fresh():
        key=host.word()
        require(key not in taken)
        taken.add(key)
        return key

    def integer():
        host.accept('const')
        host.expect('int')
        key=fresh()
        host.expect('=')
        return key

    count=integer()
    host.expect(src,'.','numel','(',')',';')
    dynamic=not block
    if dynamic:
        # A dynamic reduction must provide an independently proved block width.
        key=integer()
        literal=host.take()
        require(re.fullmatch(r'[1-9][0-9]{0,3}',literal))
        block=int(literal)
        require(2<=block<=1024 and block & (block-1)==0)
        host.expect(';')
        widths={literal,key}
    else:
        widths={str(block)}
    groups=None

    def extent():
        if groups and host.accept(groups):
            return
        host.expect('(',count,'+')
        if not host.accept(str(block-1)):
            require(host.take() in widths)
            host.expect('-','1')
        host.expect(')','/')
        require(host.take() in widths)

    # Optional block width followed by an optional reusable grid size.
    for _ in range(2):
        if not host.tokens or host.tokens[-1] not in ('int','const'):
            break
        key=integer()
        if len(widths)==1 and host.accept(str(block)):
            widths.add(key)
        else:
            extent()
            groups=key
        host.expect(';')
        if groups:
            break
    out=host.output()
    require(out not in taken)
    host.expect('empty','(','{')
    extent()
    host.expect('}',',',src,'.','options','(',')',')',';',kernel,'<<<')
    extent()
    host.expect(',')
    require(host.take() in widths)
    if dynamic:
        host.expect(',')
        if host.accept('sizeof'):
            host.expect('(','float',')','*')
            require(host.take() in widths)
        else:
            require(host.take() in widths)
            host.expect('*','sizeof','(','float',')')
    return out,count,block


def _linear(host,src,kernel,plan,taken):
    """Prove full output coverage for a one-dimensional launch."""
    def fresh():
        key=host.word()
        require(key not in taken)
        taken.add(key)
        return key

    def extent():
        host.accept('const')
        require(host.take() in ('int','auto'))
        key=fresh()
        host.expect('=',src,'.','numel','(',')',';')
        return key

    def allocate():
        key=host.output()
        require(key not in taken)
        taken.add(key)
        # Every live lane makes exactly one store without reading the output.
        # This allows eliminating a redundant zero fill on the proved grid.
        require(host.take() in ('empty_like','zeros_like'))
        host.expect('(',src,')',';')
        return key

    # The size read and allocations are independent. Require one fresh
    # buffer for each proved destination, in any declaration order.
    count=None
    names=[]
    for _ in range(2+len(plan.extra_stores)):
        first=host.tokens[-1] if host.tokens else None
        if first in ('int','const') or (first=='auto' and len(host.tokens)>=4 and host.tokens[-4]==src):
            require(count is None)
            count=extent()
        else:
            names.append(allocate())
    require(count is not None)
    out=tuple(names) if plan.extra_stores else names[0]
    groups=None
    fixed=None
    def fixed_grid():
        require(plan.grid_stride and not plan.tile)
        literal=host.take()
        require(re.fullmatch(r'[1-9][0-9]{0,8}',literal))
        return int(literal)

    if host.tokens and host.tokens[-1] in ('constexpr','const','int'):
        if not host.accept('constexpr'):
            host.accept('const')
        host.expect('int')
        width=fresh()
        host.expect('=')
        literal=host.take()
        require(re.fullmatch(r'[1-9][0-9]{0,3}',literal))
        block=int(literal)
        widths={literal,width}
        host.expect(';')

        def ceil_div():
            host.expect('(',count,'+')
            if not host.accept(str(block-1)):
                require(host.take() in widths)
                host.expect('-','1')
            host.expect(')','/')
            require(host.take() in widths)

        if host.tokens and host.tokens[-1] in ('const','int'):
            host.accept('const')
            host.expect('int')
            groups=fresh()
            host.expect('=')
            ceil_div()
            host.expect(';')
        host.expect(kernel,'<<<')
        if groups:
            host.expect(groups)
        elif host.tokens and host.tokens[-1]!='(':
            fixed=fixed_grid()
        else:
            ceil_div()
    else:
        host.expect(kernel,'<<<')
        if host.accept('('):
            host.expect(count,'+')
            extra=host.take()
            require(re.fullmatch(r'0|[1-9][0-9]{0,3}',extra))
            block=int(extra)+1
            host.expect(')','/',str(block))
        else:
            fixed=fixed_grid()
            require(len(host.tokens)>=2 and re.fullmatch(r'[1-9][0-9]{0,3}',host.tokens[-2]))
            block=int(host.tokens[-2])
        widths={str(block)}
    require(block<=1024 and (not plan.tile or block==plan.tile))
    require(fixed is None or fixed*block<2**31)
    host.expect(',')
    require(host.take() in widths)
    if plan.dynamic_shared:
        host.expect(',')
        require(host.take() in widths)
        host.expect('*','sizeof','(','float',')')
    return out,count,block,fixed


def _arguments(host, args, dest, roles, count=None):
    """Bind each declared input exactly once, in proved device ABI order."""
    slots={key:(index,kind) for index,(key,kind) in enumerate(args)}
    destinations=dest if type(dest) is tuple else (dest,)
    pending=set(destinations)
    require(roles.count('size')==int(count is not None) and roles.count('write')==len(pending)
            and len(roles)==len(slots)+len(pending)+roles.count('size'))
    order=[]
    for i,role in enumerate(roles):
        if i:
            host.expect(',')
        key=host.word()
        if role=='size':
            require(key==count)
            order.append('size')
            continue
        if role=='write':
            require(key in pending)
            pending.remove(key)
            order.append(('out',destinations.index(key)))
        else:
            require(key in slots and slots[key][1]==role)
            order.append(slots.pop(key)[0])
        if role!='scalar':
            host.expect('.','data_ptr','<','float','>','(',')')
    require(not slots and not pending)

    def prepare(inputs):
        import numpy as np
        from .cupy_ops import ndarray
        require(len(inputs)==len(args))
        first=None
        values=[]
        for (_,kind),value in zip(args,inputs):
            if kind=='scalar':
                # Reject implicit conversions from tensors, strings and boolean flags.
                require(type(value) in (float,np.float32) and isfinite(value)
                        and abs(float(value))<=float(np.finfo(np.float32).max))
                values.append(np.float32(value))
            else:
                require(isinstance(value,torch.Tensor) and value.is_mps and value.dtype==torch.float32
                        and value.layout==torch.strided and value.is_contiguous() and not value.is_neg())
                if first is None:
                    first=value
                require(first.shape==value.shape)
                values.append(ndarray(value))
        def pack(out):
            outputs=out if type(dest) is tuple else (out,)
            return tuple(ndarray(outputs[index[1]]) if type(index) is tuple else np.int32(first.numel()) if index=='size'
                         else values[index] for index in order)
        return first,pack

    return prepare


def _rectangular(host,plan,args,src,public,kernel,taken):
    """Check a packed empty_like wrapper with explicit dim3 grid and block."""
    axes='xyz' if 'depth' in plan.args else 'xy'
    dims=('width','height','depth')[:len(axes)]
    roles=plan.args[:len(args)+1]
    packed='zyx' if len(axes)==3 else 'i'
    require(not plan.tile and sorted(plan.args[len(roles):])==sorted(dims)
            and all(layout==packed for kind,layout in zip(roles,plan.layouts) if kind!='scalar'))

    def fresh():
        var=host.word()
        require(var not in taken and var!='dim3')
        taken.add(var)
        return var

    # Allocation and size reads are independent. Parse exactly one allocation
    # and one size per axis in source order, with no intervening mutations.
    dest=None
    extents={}
    for _ in range(len(axes)+1):
        const=host.accept('const')
        kind=host.take()
        if kind=='torch':
            host.expect('::','Tensor')
        var=fresh()
        host.expect('=')
        if host.accept('torch'):
            require(dest is None and not const and kind in ('auto','torch'))
            dest=var
            host.expect('::','empty_like','(',src,')',';')
            continue
        require(kind in ('int','auto'))
        host.expect(src,'.','size','(')
        axis=host.take()
        require(axis in ('0','1','2') and int(axis)<len(axes))
        kind=dims[-1-int(axis)]
        require(kind not in extents)
        extents[kind]=var
        host.expect(')',';')
    require(dest is not None and len(extents)==len(axes))
    host.expect('dim3')
    block=fresh()
    host.expect('(')
    widths=[]
    for i,axis in enumerate(axes):
        if i:
            host.expect(',')
        width=host.take()
        require(re.fullmatch(r'[1-9][0-9]{0,3}',width))
        widths.append(int(width))
    host.expect(')',';','dim3')
    require(prod(widths)<=1024 and (len(axes)==2 or widths[2]<=64))
    grid=fresh()
    host.expect('(')
    for i,axis in enumerate(axes):
        if i:
            host.expect(',')
        host.expect('(',extents[dims[i]],'+')
        if host.accept(block):
            host.expect('.',axis,'-','1',')','/',block,'.',axis)
        else:
            host.expect(str(widths[i]-1),')','/',str(widths[i]))
    host.expect(')',';',kernel,'<<<',grid,',',block,'>>>','(')
    prepare=_arguments(host,args,dest,roles)
    for kind in plan.args[len(roles):]:
        host.expect(',',extents[kind])
    host.expect(')',';','return',dest,';','}')
    require(not host.tokens)
    block_shape=tuple(widths)

    def call(*inputs):
        from .cuda_launch import launch
        import numpy as np
        first,pack=prepare(inputs)
        require(first.ndim==len(axes))
        sizes=tuple(reversed(first.shape))
        require(0<prod(sizes)<2**31 and all(v+b-1<2**31 for v,b in zip(sizes,widths)))
        groups=tuple((v+b-1)//b for v,b in zip(sizes,widths))
        require(all(g<=65535 for g in groups[1:]))
        out=torch.empty_like(first)
        values=pack(out)
        values+=tuple(np.int32(sizes[dims.index(k)]) for k in plan.args[len(roles):])
        launch(plan,groups,block_shape,values,0,None)
        record('cpp_extension/generated')
        record('cpp_extension/dim3')
        return out

    return SimpleNamespace(**{public:call})


def _device_source(cuda):
    from .cuda_helpers import split
    try:
        units, entry = split(cuda)
    except ValueError as exc:
        raise Unsupported("Invalid device helper prefix") from exc
    names = {unit.split('(',1)[0].split()[-1] for unit in units}
    require(len(names)==len(units))
    return cuda[:len(cuda)-len(entry)], entry.lstrip(), names


def resolve(cpp,cu,functions,options):
    allowed={'extra_cflags','extra_cuda_cflags','verbose'}
    if functions is not None:
        # Inline source is compiled in memory. Never create or read build paths.
        allowed.update(('with_cuda','build_directory','extra_ldflags'))
        link=options.get('extra_ldflags',[])
        require(isinstance(link,(list,tuple)) and all(type(f) is str and f=='' for f in link))
        require(options.get('with_cuda',True) is True)
        directory=options.get('build_directory')
        require(directory is None or (type(directory) is str and directory and '\x00' not in directory))
    require(not options.keys()-allowed)
    for key in ('extra_cflags','extra_cuda_cflags'):
        flags=options.get(key,[])
        # These programs have no language-version-dependent code or macros.
        accepted=('-O2','-O3','-std=c++17','--std=c++17')
        if functions is not None:
            accepted+=('',)
        require(isinstance(flags,(list,tuple)) and all(type(f) is str and f in accepted for f in flags))
    paired=isinstance(functions,(list,tuple)) and len(functions)==2
    def unit(text):
        if isinstance(text,(tuple,list)) and len(text)==1:
            text=text[0]
        require(isinstance(text,str) and len(text)<=16384)
        if paired:
            # Only single-line comments. Reject line splices and trigraphs
            # before removing them, including ones hidden in comments.
            require('\\' not in text and '??' not in text and '\x00' not in text)
            text=re.sub(r'//[^\r\n]*','',text)
        require(text.isascii())
        return _HEADER.sub('',text,count=1).strip()
    if paired:
        from .cuda_pair import resolve_pair
        return resolve_pair(unit(cpp),unit(cu),functions)
    decl=Tokens(unit(cpp))
    vector=bool(decl.tokens and decl.tokens[-1]=='std')
    name,args=decl.signature(vector=vector)
    decl.expect(';')
    if functions is None:
        decl.expect('PYBIND11_MODULE','(','TORCH_EXTENSION_NAME',',')
        module=decl.word()
        decl.expect(')','{',module,'.','def','(')
        public=decl.take()
        require(re.fullmatch('"'+_ID+'"',public))
        public=public[1:-1]
        decl.expect(',','&',name,')',';','}')
    else:
        require(functions==name or functions==[name])
        public=name
    require(not decl.tokens)
    cuda=_CUDA_HEADER.sub('',unit(cu),count=1).strip()
    # The host calls the sole definition directly in this translation unit.
    # No symbol lookup or mangled-name resolution is needed. RawKernel still
    # requires C linkage since it looks up its entry point by string.
    prefix,cuda,helper_names=_device_source(cuda)
    require(name not in helper_names)
    if re.match(r'__global__\s+void\b',cuda):
        cuda='extern "C" '+cuda
    start=re.match(r'extern\s+"C"\s+__global__\s+void\s+('+_ID+r')\s*\(',cuda)
    require(start)
    kernel=start[1]
    wrapper=re.search(r'\bstd\s*::\s*vector\b' if vector else r'\btorch\s*::\s*Tensor\b',cuda)
    require(wrapper)
    plan=lower(prefix+cuda[:wrapper.start()].strip(),kernel)
    require(plan and (plan.bound or plan.reduction) and bool(plan.extra_stores)==vector)
    host=Tokens(cuda[wrapper.start():])
    require(host.signature(vector=vector)==(name,args))
    host.expect('{')
    src=next(key for key,kind in args if kind=='read')
    taken={key for key,_ in args}|{name,kernel}
    require(len(taken)==len(args)+2)
    if plan.layouts:
        return _rectangular(host,plan,args,src,public,kernel,taken)
    fixed=None
    if plan.reduction:
        block=plan.tile
        out,count,block=_compact(host,src,kernel,block,taken)
    else:
        out,count,block,fixed=_linear(host,src,kernel,plan,taken)
    host.expect('>>>','(')
    prepare=_arguments(host,args,out,plan.args,count if plan.bound else None)
    host.expect(')',';','return')
    if vector:
        host.expect('{')
        returned=[host.word()]
        while host.accept(','):
            returned.append(host.word())
        require(len(returned)==len(out) and set(returned)==set(out))
        host.expect('}')
    else:
        host.expect(out)
    host.expect(';','}')
    require(not host.tokens)

    def call(*inputs):
        from .cuda_launch import launch
        first,pack=prepare(inputs)
        n=first.numel()
        require(0<n<2**31-block and (plan.bound or n%block==0))
        groups=fixed or (n+block-1)//block
        if vector:
            y=tuple(torch.empty_like(first) for _ in out)
        else:
            y=first.new_empty((groups,)) if plan.reduction else torch.empty_like(first)
        values=pack(y)
        launch(plan,(groups,),(block,),values,4*block if plan.dynamic_shared else 0,None)
        record('cpp_extension/generated')
        if vector:
            record('cpp_extension/vector_result')
            return [y[out.index(key)] for key in returned]
        return y

    return SimpleNamespace(**{public:call})


def resolve_files(cpp, units, options):
    """Link a complete set of independently checked CUDA wrappers by signature."""
    require(2 <= len(units) <= 8)
    decl = Tokens(_HEADER.sub('', cpp, count=1))
    signatures = {}
    for _ in units:
        vector = bool(decl.tokens and decl.tokens[-1] == 'std')
        name, args = decl.signature(vector=vector)
        decl.expect(';')
        require(name not in signatures)
        signatures[name] = (args, vector)
    decl.expect('PYBIND11_MODULE', '(', 'TORCH_EXTENSION_NAME', ',')
    module = decl.word()
    require(module not in signatures)
    decl.expect(')', '{')
    exports = {}
    for _ in units:
        decl.expect(module, '.', 'def', '(')
        public = decl.take()
        require(re.fullmatch('"'+_ID+'"', public))
        decl.expect(',', '&')
        target = decl.word()
        require(target in signatures and target not in exports and public[1:-1] not in exports.values())
        exports[target] = public[1:-1]
        decl.expect(')', ';')
    decl.expect('}')
    require(not decl.tokens)

    # No cross-unit calls or hidden translation units. Reuse the single-kernel
    # verifier for every source, including its flags and argument permutation.
    linked = {}
    symbols = set(signatures)
    for unit in units:
        cuda = _HEADER.sub('', unit, count=1).strip()
        _, entry, helper_names = _device_source(cuda)
        require(not symbols.intersection(helper_names))
        symbols.update(helper_names)
        kernel = re.match(r'extern\s+"C"\s+__global__\s+void\s+('+_ID+r')\s*\(', entry.lstrip())
        wrapper = re.search(r'\b(std\s*::\s*vector|torch\s*::\s*Tensor)\b', cuda)
        require(kernel and wrapper and kernel[1] not in symbols)
        symbols.add(kernel[1])
        vector = wrapper[1].startswith('std')
        name, args = Tokens(cuda[wrapper.start():]).signature(vector=vector)
        require(name in signatures and (args, vector) == signatures[name] and exports[name] not in linked)
        params = ', '.join(('float ' if kind=='scalar' else 'torch::Tensor ')+a for a,kind in args)
        result = 'std::vector<torch::Tensor>' if vector else 'torch::Tensor'
        prototype = f'{result} {name}({params});'
        checked = resolve(prototype, unit, name, options)
        linked[exports[name]] = getattr(checked, name)
    return SimpleNamespace(**linked)
