"""Compile C++ tensor wrappers to a restricted host instruction stream.

Clang resolves the overloaded functions, implicit conversions and CUDA
launch syntax. No native extension, arbitrary host call or build step runs.
"""
import json
import operator
from types import SimpleNamespace

from ..runtime import Unsupported
from .frontend import clang, _source, from_llvm
from .ir import require

_ABI = """
namespace torch {
struct Tensor { int numel() const; int size(int) const; template<class T> T* data_ptr(); };
Tensor empty_like(Tensor);
Tensor zeros_like(Tensor);
}
struct dim3 { constexpr dim3(unsigned=1,unsigned=1,unsigned=1){} };
extern "C" int cudaConfigureCall(dim3,dim3,size_t=0,void* =nullptr);
struct mp_module {template<class F> void def(const char*, F, const char* = nullptr);};
#define PYBIND11_MODULE(name,m) void mp_bind(mp_module m)
"""
_OPS={'+':operator.add,'-':operator.sub,'*':operator.mul,'/':operator.floordiv,
      '%':operator.mod,'>':operator.gt,'<':operator.lt,'==':operator.eq,'!=':operator.ne,
      '<=':operator.le,'>=':operator.ge}


def children(node):
    return node.get('inner',[])


def typ(node):
    t=node['type']
    return t.get('desugaredQualType',t['qualType'])


def reference(n):
    while n['kind'] in ('ImplicitCastExpr','UnaryOperator','ParenExpr'):
        require(n.get('opcode','&')=='&')
        n,=children(n)
    require(n['kind']=='DeclRefExpr','Expected a direct call')
    return n['referencedDecl']


def functions(tree):
    for n in children(tree):
        if n['kind']=='FunctionDecl':
            yield n
        if n['kind'] in ('LinkageSpecDecl','NamespaceDecl'):
            yield from functions(n)


def bindings(nodes, requested):
    if requested is not None:
        if type(requested) is str:
            requested=[requested]
        require(type(requested) in (list,tuple,dict))
        return {k:k for k in requested}
    bind,=[n for n in nodes if n.get('name')=='mp_bind']
    names={}
    for call in children(children(bind)[-1]):
        member,label,func,*doc=children(call)
        require(call['kind']=='CXXMemberCallExpr' and member['name']=='def')
        while label['kind']=='ImplicitCastExpr':
            label,=children(label)
        require(label['kind']=='StringLiteral' and len(doc)<=1)
        if doc:
            d=doc[0]
            while d['kind']=='ImplicitCastExpr':
                d,=children(d)
            require(d['kind'] in ('StringLiteral','CXXDefaultArgExpr'))
        name=json.loads(label['value'])
        require(name not in names)
        names[name]=reference(func)['name']
    return names


def expr(n):
    k=n['kind']
    xs=children(n)
    if k=='DeclRefExpr':
        return ('get',reference(n)['id'])
    if k=='IntegerLiteral':
        return ('int',int(n['value']))
    if k=='CXXConstructExpr' and typ(n)=='dim3' and len(xs)==3:
        return ('dim',*map(expr,xs))
    if k in ('ParenExpr','CXXConstructExpr','CXXDefaultArgExpr','ImplicitCastExpr'):
        require(n.get('castKind') in (None,'NoOp','LValueToRValue','ConstructorConversion','IntegralCast'),
                'Unsupported host conversion')
        if n.get('castKind')=='IntegralCast':
            require(typ(n)=='unsigned int' and typ(xs[0])=='int')
        arg,=xs
        return expr(arg)
    if k=='BinaryOperator' and n['opcode'] in _OPS:
        require(all(typ(x)=='int' for x in xs),'Expected int32 host arithmetic')
        return ('binary',n['opcode'],*map(expr,xs))
    if k=='CXXMemberCallExpr':
        member,*args=xs
        name=member['name']
        require(member['kind']=='MemberExpr' and name in ('numel','size','data_ptr'))
        if name=='data_ptr':
            require(typ(n) in ('float *','int *','half *','__half *','_Float16 *'))
            return ('ptr',typ(n),expr(children(member)[0]))
        return (name,expr(children(member)[0]),*map(expr,args))
    if k=='CallExpr':
        name=reference(xs[0])['name']
        require(name in ('empty_like','zeros_like') and len(xs)==2,'Unknown host function')
        return (name,expr(xs[1]))
    raise Unsupported('Unsupported Clang expression '+k)


def statements(nodes, devices, ir):
    actions=[]
    for n in nodes:
        k=n['kind']
        xs=children(n)
        if k=='DeclStmt':
            for v in xs:
                require(v['kind']=='VarDecl' and not v.get('storageClass'))
                arg,=children(v)
                actions.append(('set',v['id'],expr(arg)))
        elif k=='CUDAKernelCallExpr':
            fn,config,*args=xs
            kernel=devices[reference(fn)['id']]
            cfg,grid,block,shared,stream=children(config)
            require(reference(cfg)['name']=='cudaConfigureCall'
                    and shared['kind']==stream['kind']=='CXXDefaultArgExpr','Unsupported launch config')
            actions.append(('launch',from_llvm(ir,kernel),expr(grid),expr(block),*map(expr,args)))
        elif k=='IfStmt':
            cond,yes,*no=xs
            def branch(x):
                return statements(children(x) if x['kind']=='CompoundStmt' else [x],devices,ir)
            actions.append(('if',expr(cond),branch(yes),branch(no[0]) if no else ()))
        elif k=='ReturnStmt':
            actions.append(('return',expr(xs[0])))
        else:
            raise Unsupported('Unsupported Clang statement '+k)
    return tuple(actions)


def make_host(fn, devices, ir):
    *params,body=children(fn)
    require(body['kind']=='CompoundStmt' and typ(fn).startswith('torch::Tensor ('))
    require(all(p['kind']=='ParmVarDecl' and typ(p) in ('torch::Tensor','int','float')
                and not children(p) for p in params))
    program=statements(children(body),devices,ir)

    def call(*values):
        import torch
        require(len(values)==len(params) and not torch.is_grad_enabled(),'Inference arguments required')
        env={}
        ready=set()
        owned=set()
        for p,v in zip(params,values):
            if typ(p)=='torch::Tensor':
                require(type(v) is torch.Tensor and v.is_mps and v.is_contiguous()
                        and v.dtype in (torch.float32,torch.float16,torch.int32) and not v.requires_grad
                        and 0<v.numel()<=2**26,'Expected contiguous MPS input')
                ready.add(v)
            else:
                require(type(v) is (int if typ(p)=='int' else float),'Wrong host scalar')
                if type(v) is int:
                    require(-2**31<=v<2**31)
            env[p['id']]=v

        def value(op):
            tag,*xs=op
            if tag=='get':
                return env[xs[0]]
            if tag=='int':
                return xs[0]
            if tag=='dim':
                return tuple(map(value,xs))
            if tag=='binary':
                operator_id,a,b=xs
                l,r=value(a),value(b)
                if operator_id in ('/','%'):
                    require(l>=0 and r>0,'Invalid host division')
                result=_OPS[operator_id](l,r)
                require(-2**31<=result<2**31,'Host arithmetic overflow')
                return result
            if tag=='ptr':
                t=value(xs[1])
                require(t.dtype=={'float *':torch.float32,'int *':torch.int32}.get(xs[0],torch.float16))
                return t
            t=value(xs[0])
            if tag=='numel':
                return t.numel()
            if tag=='size':
                return t.size(value(xs[1]))
            require(tag in ('empty_like','zeros_like') and len(owned)<32)
            out=torch.empty_like(t)
            owned.add(out)
            if tag=='zeros_like':
                ready.add(out.zero_())
            return out

        def execute(ops):
            for tag,*xs in ops:
                if tag=='set':
                    env[xs[0]]=value(xs[1])
                elif tag=='if':
                    result=execute(xs[1] if value(xs[0]) else xs[2])
                    if result is not None:
                        return result
                elif tag=='launch':
                    kernel,grid,block,*args=xs
                    vs=list(map(value,args))
                    writes=[]
                    for (role,_),v in zip(kernel.parameters,vs,strict=True):
                        require(role!='atomic','Atomic wrappers require an initialization contract')
                        if role=='write':
                            require(v in owned,'Cannot overwrite extension input')
                            writes.append(v)
                        if role=='read':
                            require(v in ready,'Uninitialized host buffer')
                    kernel.launch(value(grid),value(block),vs,full=True)
                    ready.update(writes)
                else:
                    out=value(xs[0])
                    require(out in ready,'Uninitialized result')
                    return out
        result=execute(program)
        require(result is not None,'Missing return')
        return result
    return call


def resolve(cpp, cu, requested, options):
    require(not options.keys()-{'verbose','extra_cuda_cflags','extra_cflags','with_cuda'}
            and options.get('with_cuda',True) is True,'Unsupported build options')
    for key in ('extra_cuda_cflags','extra_cflags'):
        flags=options.get(key,())
        require(type(flags) in (list,tuple) and all(f in ('-std=c++17','--std=c++17') for f in flags),
                'Compiler mode uses fixed C++17 options')
    def unit(src):
        if type(src) in (list,tuple):
            src,=src
        return _ABI+_source(src)
    try:
        declarations=list(functions(json.loads(clang(unit(cpp),ast=True))))
        names=bindings(declarations,requested)
        require(names and all(type(n) is str and n.isidentifier() and not n.startswith('__') for n in names))
        sources=cu if type(cu) in (tuple,list) else [cu]
        require(1<=len(sources)<=8,'Expected one to eight CUDA units')
        modules=[]
        for src in sources:
            code=unit(src)
            nodes=list(functions(json.loads(clang(code,ast='device'))))
            devices={n['id']:n['mangledName'] for n in nodes
                     if any(x['kind']=='CUDAGlobalAttr' for x in children(n))}
            modules.append((nodes,devices,clang(code)))
        exports={}
        for public,target in names.items():
            decl,=[n for n in declarations if n.get('name')==target]
            require(all(p['kind']=='ParmVarDecl' for p in children(decl)))
            (fn,devices,ir),=[(n,kernels,text) for nodes,kernels,text in modules for n in nodes
                              if n.get('name')==target and typ(n)==typ(decl)
                              and any(x['kind']=='CompoundStmt' for x in children(n))]
            exports[public]=make_host(fn,devices,ir)
        return SimpleNamespace(**exports)
    except (IndexError,KeyError,TypeError,ValueError) as exc:
        raise Unsupported('Unsupported or ambiguous Clang binding') from exc
