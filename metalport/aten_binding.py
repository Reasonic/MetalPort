"""Validate self-contained ATen CUDA implementation units without loading a binary."""
import re
from types import SimpleNamespace

import numpy as np
import torch

from .cuda_binding import Tokens, require
from .cuda_subset import lower
from .runtime import record, check_inference

_HEADERS={'ATen/Operators.h','torch/all.h','torch/library.h','cuda.h','cuda_runtime.h',
          'ATen/cuda/CUDAContext.h','ATen/ATen.h','torch/extension.h'}


def _wrapper(tokens, kernel, plan, *, cpu=False):
    t=tokens
    inplace=t.accept('void')
    if not inplace:
        t.expect('at','::','Tensor')
    name=t.word()
    taken={kernel,name}
    require(len(taken)==2)
    def fresh():
        k=t.word()
        require(k not in taken)
        taken.add(k)
        return k

    t.expect('(')
    reads=[]
    scalars=[]
    dest=None
    while True:
        require(len(taken)<10 and not dest)
        if t.accept('double') or t.accept('float'):
            scalars.append(fresh())
        else:
            const=t.accept('const')
            t.expect('at','::','Tensor','&')
            if const:
                require(not scalars)
                reads.append(fresh())
            else:
                dest=fresh()
        if t.accept(')'):
            break
        t.expect(',')
    require(reads and inplace==bool(dest))
    tensors=reads+([dest] if dest else [])
    t.expect('{')
    for a,b in zip(tensors,tensors[1:]):
        t.expect('TORCH_CHECK','(',a,'.','sizes','(',')','=','=',b,'.','sizes','(',')',')',';')
    for a in tensors:
        t.expect('TORCH_CHECK','(',a,'.','dtype','(',')','=','=', 'at','::','kFloat',')',';')
    if inplace:
        t.expect('TORCH_CHECK','(',dest,'.','is_contiguous','(',')',')',';')
    for a in tensors:
        t.expect('TORCH_INTERNAL_ASSERT','(',a,'.','device','(',')','.','type','(',')','=','=',
                 'at','::','DeviceType','::','CPU' if cpu else 'CUDA',')',';')
    local=[]
    for a in reads:
        t.expect('at','::','Tensor')
        local.append(fresh())
        t.expect('=',a,'.','contiguous','(',')',';')
    if not inplace:
        t.expect('at','::','Tensor')
        dest=fresh()
        t.expect('=')
        require(t.take() in (('at','torch') if cpu else ('at',)))
        t.expect('::','empty','(',local[0],'.','sizes','(',')',',',local[0],'.','options','(',')',')',';')
    roles={k:('scalar',len(reads)+i) for i,k in enumerate(scalars)}
    for i,a in enumerate(local+[dest]):
        if a!=dest:
            t.expect('const')
        t.expect('float','*')
        key=fresh()
        t.expect('=',a,'.','data_ptr','<','float','>','(',')',';')
        roles[key]=('write',None) if a==dest else ('read',i)
    signature=(len(reads),len(scalars),inplace)
    if cpu:
        # Only verify the companion CPU definition and its ABI. CPU dispatch
        # is never substituted for a missing or invalid Metal implementation.
        t.expect('for','(','int64_t')
        idx=fresh()
        t.expect('=','0',';',idx,'<',dest,'.','numel','(',')',';',idx,'+','+',')','{')
        write=next(k for k,v in roles.items() if v[0]=='write')
        t.expect(write,'[',idx,']','=')
        del roles[write]
        for i in range(len(roles)):
            if i:
                require(t.take() in ('+','-','*'))
            operand=t.word()
            require(operand in roles)
            if roles.pop(operand)[0]=='read':
                t.expect('[',idx,']')
        t.expect(';','}')
        if not inplace:
            t.expect('return',dest,';')
        t.expect('}')
        return name,signature
    t.expect('int')
    count=fresh()
    roles[count]=('size',None)
    t.expect('=',local[0],'.','numel','(',')',';','cudaStream_t')
    stream=fresh()
    t.expect('=','at','::','cuda','::','getCurrentCUDAStream','(',')',';',kernel,'<<<','(',count,'+')
    extra=t.take()
    require(re.fullmatch('0|[1-9][0-9]{0,3}',extra))
    width=int(extra)+1
    require(width<=1024 and not plan.layouts and not plan.tile and plan.bound and not plan.dynamic_shared)
    t.expect(')','/',str(width),',',str(width),',','0',',',stream,'>>>','(')
    slots=[]
    for index,role in enumerate(plan.args):
        if index:
            t.expect(',')
        arg=t.word()
        require(arg in roles and roles[arg][0]==role)
        slots.append(roles.pop(arg))
    require(not roles)
    t.expect(')',';')
    if not inplace:
        t.expect('return',dest,';')
    t.expect('}')

    def call(*args):
        from .cupy_ops import ndarray
        from .cuda_launch import launch
        require(len(args)==len(reads)+len(scalars)+int(inplace))
        inputs=args[:len(reads)]
        values=args[len(reads):len(reads)+len(scalars)]
        for x in inputs+args[len(reads)+len(scalars):]:
            require(isinstance(x,torch.Tensor) and x.is_mps and x.dtype==torch.float32
                    and x.layout==torch.strided and x.shape==inputs[0].shape and not x.is_neg())
        check_inference('aten/checked',inputs[0])
        require(all(type(v) in (float,np.float32) and abs(float(v))<=float(np.finfo(np.float32).max)
                    for v in values))
        n=inputs[0].numel()
        require(0<n<=2**31-width)
        if inplace:
            out=args[-1]
            require(out.is_contiguous() and all(out.untyped_storage().data_ptr()!=v.untyped_storage().data_ptr()
                                                for v in inputs))
        else:
            out=inputs[0].new_empty(inputs[0].shape)
        bound=[ndarray(v.contiguous()) for v in inputs]+[np.float32(v) for v in values]
        fixed={'size':np.int32(n),'write':ndarray(out)}
        params=tuple(fixed[k] if i is None else bound[i] for k,i in slots)
        launch(plan,((n+width-1)//width,),(width,),params,0,None)
        record('aten/checked')
        if not inplace:
            return out
    call.signature=signature
    return name,call


def resolve_aten(code):
    """Return a local implementation namespace. Do not mutate torch.ops."""
    require(type(code) is str and len(code)<=65536 and code.isascii() and '\\' not in code)
    code=re.sub(r'(?m)^[ \t]*//[^\n]*','',code).strip()
    while code.startswith('#include'):
        header,sep,code=code.partition('\n')
        match=re.fullmatch(r'#include[ \t]+<([^>]+)>[ \t]*',header)
        require(match and match[1] in _HEADERS)
        code=code.lstrip()
    top=re.match(r'namespace\s+([a-zA-Z]\w*)\s*\{',code)
    require(top)
    text=code[top.end():].strip()
    # Lower each unmangled source definition in isolation. Only the checked
    # host stub calls it, so the CUDA C++ symbol never crosses a driver ABI.
    parts=re.split(r'(?=\b__global__\b|\bTORCH_LIBRARY_IMPL\b)',text)
    require(3<=len(parts)<=10 and parts[0]=='' and parts[-1].startswith('TORCH_LIBRARY_IMPL'))
    funcs={}
    names=set()
    for unit in parts[1:-1]:
        match=re.match(r'__global__\s+void\s+([a-zA-Z]\w*)\s*\(',unit)
        require(match and match[1] not in names)
        kernel=match[1]
        names.add(kernel)
        level=0
        for i,c in enumerate(unit):
            if c=='{':
                level+=1
            elif c=='}':
                level-=1
                if not level:
                    break
        require(level==0 and unit[i]=='}')
        plan=lower('extern "C" '+unit[:i+1],kernel)
        require(plan)
        tokens=Tokens(unit[i+1:])
        name,fn=_wrapper(tokens,kernel,plan)
        require(name not in names and not tokens.tokens)
        names.add(name)
        funcs[name]=fn
    t=Tokens(parts[-1])
    t.expect('TORCH_LIBRARY_IMPL','(',top[1],',','CUDA',',')
    module=t.word()
    require(module not in names)
    t.expect(')','{')
    exports={}
    while funcs:
        t.expect(module,'.','impl','(')
        public=t.take()
        require(re.fullmatch('"[a-zA-Z][a-zA-Z0-9_]*"',public) and public[1:-1] not in exports)
        t.expect(',','&')
        fn=t.word()
        require(fn in funcs)
        exports[public[1:-1]]=funcs.pop(fn)
        t.expect(')',';')
    t.expect('}','}')
    require(not t.tokens)
    return top[1], SimpleNamespace(**exports)


def _declaration(schema):
    match=re.fullmatch(r'([A-Za-z]\w*)\(([^"]+)\)\s*->\s*(Tensor|\(\))',schema)
    require(match)
    output=match[3]=='()'
    types=[]
    names=set()
    for arg in match[2].split(','):
        param=re.fullmatch(r'\s*(Tensor|float|Tensor\([a-z]!\))\s+([A-Za-z]\w*)\s*',arg)
        require(param and param[2] not in names)
        names.add(param[2])
        types.append(param[1] if '(' not in param[1] else 'out')
    nt,nf=types.count('Tensor'),types.count('float')
    require(nt and types==['Tensor']*nt+['float']*nf+['out']*output)
    return match[1],(nt,nf,output)


def validate_companion(code,namespace,module):
    """Check a declaration unit, including optional pointwise CPU definitions."""
    require(type(code) is str and len(code)<=65536 and code.isascii() and '\\' not in code)
    code=re.sub(r'/\*.*?\*/',' ',code,flags=re.S)
    code=re.sub(r'(?m)^[ \t]*//[^\n]*','',code).strip()
    while code.startswith('#include'):
        header,sep,code=code.partition('\n')
        match=re.fullmatch(r'#include[ \t]+<([^>]+)>[ \t]*',header)
        require(match and match[1] in _HEADERS|{'Python.h','vector'})
        code=code.lstrip()
    # Preserve schema strings separately. Tokens otherwise only accepts
    # identifier strings, preventing embedded operators and escape sequences.
    declared={}
    def schema(match):
        key,sig=_declaration(match[1])
        require(key not in declared)
        declared[key]=sig
        return 'def("'+key+'")'
    t=Tokens(re.sub(r'\bdef\s*\(\s*"([^"\n]+)"\s*\)',schema,code))
    expected={key:fn.signature for key,fn in vars(module).items()}
    require(declared==expected)
    if t.accept('extern'):
        t.expect('"C"','{','PyObject','*','PyInit__C','(','void',')','{','static','struct','PyModuleDef')
        var=t.word()
        t.expect('=','{','PyModuleDef_HEAD_INIT',',','"','_C','"',',','NULL',',','-','1',',','NULL',',',
                 '}',';','return','PyModule_Create','(','&',var,')',';','}','}')
    nested=t.accept('namespace')
    if nested:
        t.expect(namespace,'{')
    cpu={}
    while not t.accept('TORCH_LIBRARY'):
        require(len(cpu)<len(declared))
        name,sig=_wrapper(t,None,None,cpu=True)
        require(name not in cpu)
        cpu[name]=sig
    t.expect('(',namespace,',')
    binding=t.word()
    t.expect(')','{')
    for _ in range(len(expected)):
        t.expect(binding,'.','def','(')
        key=t.take()
        require(key.startswith('"') and key.endswith('"') and key[1:-1] in declared)
        declared.pop(key[1:-1])
        t.expect(')',';')
    t.expect('}')
    if cpu:
        require(len(cpu)==len(expected))
        t.expect('TORCH_LIBRARY_IMPL','(',namespace,',','CPU',',')
        binding=t.word()
        t.expect(')','{')
        while cpu:
            t.expect(binding,'.','impl','(')
            key=t.take()
            require(key.startswith('"') and key.endswith('"') and key[1:-1] in expected)
            t.expect(',','&')
            fn=t.word()
            require(fn in cpu and cpu.pop(fn)==expected.pop(key[1:-1]))
            t.expect(')',';')
        t.expect('}')
    if nested:
        t.expect('}')
    require(not t.tokens)
