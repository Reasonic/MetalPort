"""Compile C++ tensor wrappers to a restricted host instruction stream.

Clang resolves the overloaded functions, implicit conversions and CUDA
launch syntax. No native extension, arbitrary host call or build step runs.
"""
import json
import operator
import re
from types import SimpleNamespace

from ..runtime import Unsupported
from .frontend import clang, _source, from_llvm, link_device
from .ir import require

_ABI = """
namespace torch {
struct Device {bool is_cuda() const; operator int() const;};
struct Tensor {
    int numel() const; int size(int) const; long sizes() const;
    bool is_contiguous() const; bool is_cuda() const;
    int scalar_type() const; Device device() const;
    template<class T> T* data_ptr() const;
};
template<class T> T wrap_pybind_function(T f){return f;}
Tensor empty_like(Tensor);
Tensor zeros_like(Tensor);
}
void mp_check(bool);
#define TORCH_CHECK(test,...) mp_check(bool(test))
#define C10_CUDA_KERNEL_LAUNCH_CHECK() mp_check(true)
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


def unit(src):
    if type(src) in (tuple,list):
        src,=src
    require(type(src) is str and len(src)<=131072 and '\0' not in src and '\\\n' not in src and '\\\r' not in src)
    # Permit single-line function-like macros. Keep all includes in the
    # fixed declaration ABI, disallow token pasting and escaped directives.
    src=re.sub(r'//[^\\\n]*$','',src,flags=re.M)
    src=re.sub(r'^[ \t]*#include <(?:torch/types|stdio|c10/cuda/CUDAException)\.h>[ \t]*$','',src,flags=re.M)
    lines=[]
    for line in src.split('\n'):
        if re.fullmatch(r'[ \t]*#define [A-Za-z_]\w*\([A-Za-z_, ]*\) +[^\\]+',line):
            require('##' not in line and '_Pragma' not in line and '%:' not in line
                    and '??' not in line and line.isascii() and '__has_include' not in line)
            lines.append(line)
        else:
            lines.append(_source(line))
    return _ABI+'\n'.join(lines)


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
        if func['kind']=='CallExpr':
            wrapper,func=children(func)
            require(reference(wrapper)['name']=='wrap_pybind_function','Unknown binding adapter')
        names[name]=reference(func)['name']
    return names


def expr(n):
    k=n['kind']
    xs=children(n)
    if k=='DeclRefExpr':
        return ('get',reference(n)['id'])
    if k=='CXXBoolLiteralExpr':
        return ('int',n['value'])
    if k=='IntegerLiteral':
        return ('int',int(n['value']))
    if k=='CXXConstructExpr' and typ(n)=='dim3' and len(xs)==3:
        return ('dim',*map(expr,xs))
    if k in ('ParenExpr','CXXFunctionalCastExpr','MaterializeTemporaryExpr','ExprWithCleanups','CXXConstructExpr','CXXDefaultArgExpr','ImplicitCastExpr'):
        require(n.get('castKind') in (None,'NoOp','LValueToRValue','ConstructorConversion','IntegralCast','UserDefinedConversion'),
                'Unsupported host conversion')
        if n.get('castKind')=='IntegralCast':
            require(typ(n) in ('unsigned int','unsigned long long') and typ(xs[0])=='int')
            return ('uint',expr(xs[0]))
        arg,=xs
        return expr(arg)
    if k=='BinaryOperator' and n['opcode'] in ('&&','||'):
        return (n['opcode'],*map(expr,xs))
    if k=='BinaryOperator' and n['opcode'] in _OPS:
        require(all(typ(x) in ('int','unsigned int') for x in xs) or n['opcode'] in ('==','!='),'Expected integer host arithmetic')
        return ('binary',n['opcode'],typ(n),*map(expr,xs))
    if k=='CXXMemberCallExpr':
        member,*args=xs
        name=member['name']
        require(member['kind']=='MemberExpr' and name in ('numel','size','data_ptr','sizes','is_contiguous','is_cuda','device','scalar_type','operator int'))
        if name=='data_ptr':
            require(typ(n) in ('float *','int *','half *','__half *','_Float16 *'))
            return ('ptr',typ(n),expr(children(member)[0]))
        return (name,expr(children(member)[0]),*map(expr,args))
    if k=='CallExpr':
        name=reference(xs[0])['name']
        if name in ('empty_like','zeros_like','mp_check'):
            require(len(xs)==2)
            return (name,expr(xs[1]))
        return ('invoke',reference(xs[0])['id'],*map(expr,xs[1:]))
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
        elif k in ('CallExpr','ExprWithCleanups'):
            actions.append(('eval',expr(n)))
        elif k=='CUDAKernelCallExpr':
            fn,config,*args=xs
            kernel=devices[reference(fn)['id']]
            cfg,grid,block,shared,stream=children(config)
            require(reference(cfg)['name']=='cudaConfigureCall' and stream['kind']=='CXXDefaultArgExpr',
                    'Unsupported launch config')
            config_size=('int',0) if shared['kind']=='CXXDefaultArgExpr' else expr(shared)
            actions.append(('launch',from_llvm(ir,kernel),expr(grid),expr(block),config_size,*map(expr,args)))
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


def make_host(fn, devices, ir, nodes):
    # Link the reachable host call graph by Clang declaration identity.
    definitions={n['id']:n for n in nodes if any(c['kind']=='CompoundStmt' for c in children(n))}
    plans={}
    def link(key):
        require(key in definitions and len(plans)<64,'Unknown host function or excessive call graph')
        if key in plans:
            require(plans[key] is not None,'Recursive host wrapper')
            return
        plans[key]=None
        f=definitions[key]
        *params,body=children(f)
        require(body['kind']=='CompoundStmt' and all(p['kind']=='ParmVarDecl' and not children(p)
                and typ(p) in ('torch::Tensor','const torch::Tensor &','int','unsigned int','float') for p in params))
        program=statements(children(body),devices,ir)
        def visit(op):
            if type(op) is tuple:
                if op and op[0]=='invoke':
                    link(op[1])
                for item in op:
                    visit(item)
        visit(program)
        plans[key]=params,program
    link(fn['id'])
    params,program=plans[fn['id']]
    require(typ(fn).startswith('torch::Tensor ('))
    returned=program[-1][1] if program and program[-1][0]=='return' else None

    def call(*values):
        import torch
        require(len(values)==len(params) and not torch.is_grad_enabled(),'Inference arguments required')
        env={}
        ready=set()
        owned=set()
        original=None
        external=None
        for p,v in zip(params,values):
            if typ(p) in ('torch::Tensor','const torch::Tensor &'):
                require(type(v) is torch.Tensor and v.is_mps and v.is_contiguous()
                        and v.dtype in (torch.float32,torch.float16,torch.int32) and not v.requires_grad
                        and 0<v.numel()<=2**26,'Expected contiguous MPS input')
                if returned==('get',p['id']) and typ(p)=='torch::Tensor':
                    require(not any(type(t) is torch.Tensor and t.untyped_storage().data_ptr()==v.untyped_storage().data_ptr()
                                    for i,t in enumerate(values) if params[i] is not p),'Aliased output tensor')
                    original=v
                    external=v=v.clone()
                    owned.add(v)
                ready.add(v)
            else:
                require(type(v) is (float if typ(p)=='float' else int),'Wrong host scalar')
                if type(v) is int:
                    require(0<=v<2**32 if typ(p)=='unsigned int' else -2**31<=v<2**31)
            env[p['id']]=v

        def value(op):
            tag,*xs=op
            if tag=='get':
                require(xs[0] in env,'Unbound host declaration')
                return env[xs[0]]
            if tag=='int':
                return xs[0]
            if tag=='dim':
                return tuple(map(value,xs))
            if tag=='binary':
                operator_id,kind,a,b=xs
                l,r=value(a),value(b)
                if operator_id in ('/','%'):
                    require(l>=0 and r>0,'Invalid host division')
                result=_OPS[operator_id](l,r)
                if kind=='unsigned int':
                    return result & 0xffffffff
                require(-2**31<=result<2**31,'Host arithmetic overflow')
                return result
            if tag=='uint':
                val=value(xs[0])
                require(type(val) is int and val>=0,'Invalid unsigned size')
                return val
            if tag=='&&':
                return bool(value(xs[0]) and value(xs[1]))
            if tag=='||':
                return bool(value(xs[0]) or value(xs[1]))
            if tag=='mp_check':
                require(value(xs[0]),'Tensor precondition failed')
                return
            if tag=='invoke':
                formal,body=plans[xs[0]]
                args=list(map(value,xs[1:]))
                require(len(args)==len(formal))
                env.update({p['id']:arg for p,arg in zip(formal,args)})
                return execute(body)
            if tag=='ptr':
                t=value(xs[1])
                require(t.dtype=={'float *':torch.float32,'int *':torch.int32}.get(xs[0],torch.float16))
                return t
            t=value(xs[0])
            if tag=='device':
                return t.device
            if tag=='operator int':
                return t
            if tag=='is_cuda':
                return (t if type(t) is torch.device else t.device).type=='mps'
            if tag=='is_contiguous':
                return t.is_contiguous()
            if tag=='sizes':
                return tuple(t.shape)
            if tag=='scalar_type':
                return t.dtype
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
                if tag=='eval':
                    value(xs[0])
                elif tag=='set':
                    env[xs[0]]=value(xs[1])
                elif tag=='if':
                    result=execute(xs[1] if value(xs[0]) else xs[2])
                    if result is not None:
                        return result
                elif tag=='launch':
                    kernel,grid,block,shared,*args=xs
                    vs=list(map(value,args))
                    writes=[]
                    has_atomic=any(role=='atomic' for role,_ in kernel.parameters)
                    for (role,_),v in zip(kernel.parameters,vs,strict=True):
                        if role in ('write','atomic'):
                            require(v in owned,'Cannot overwrite extension input')
                            writes.append(v)
                        if role=='read' or (has_atomic and role!='scalar'):
                            require(v in ready,'Uninitialized host buffer')
                    kernel.launch(value(grid),value(block),vs,full=not has_atomic,shared_mem=value(shared))
                    ready.update(writes)
                else:
                    out=value(xs[0])
                    require(type(out) in (float,int,bool) or out in ready,'Uninitialized result')
                    return out
        result=execute(program)
        require(type(result) is torch.Tensor,'Missing tensor return')
        if original is not None and result is external:
            original.copy_(result)
            return original
        return result
    return call


def resolve(cpp, cu, requested, options):
    require(not options.keys()-{'verbose','extra_cuda_cflags','extra_cflags','with_cuda','extra_ldflags'}
            and options.get('with_cuda',True) is True,'Unsupported build options')
    link=options.get('extra_ldflags',())
    require(type(link) in (tuple,list) and all(f=='' for f in link),'No native linking options')
    for key in ('extra_cuda_cflags','extra_cflags'):
        flags=options.get(key,())
        require(type(flags) in (list,tuple) and all(f in ('','-std=c++17','--std=c++17') for f in flags),
                'Compiler mode uses fixed C++17 options')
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
        linked=link_device(tuple(mod[2] for mod in modules))
        exports={}
        for public,target in names.items():
            decl,=[n for n in declarations if n.get('name')==target]
            require(all(p['kind']=='ParmVarDecl' for p in children(decl)))
            (fn,devices,ir,local),=[(n,kernels,text,nodes) for nodes,kernels,text in modules for n in nodes
                              if n.get('name')==target and typ(n)==typ(decl)
                              and any(x['kind']=='CompoundStmt' for x in children(n))]
            exports[public]=make_host(fn,devices,linked,local)
        return SimpleNamespace(**exports)
    except (IndexError,KeyError,TypeError,ValueError) as exc:
        raise Unsupported('Unsupported or ambiguous Clang binding') from exc
