"""Check an allocating unary wrapper paired with a caller-owned output."""
from types import SimpleNamespace
import re
import torch
from .cuda_binding import Tokens,_ID,_arguments,require
from .cuda_subset import lower
from .runtime import record


def _preamble(text):
    # Recognize only complete validation macros. No preprocessor expansion,
    # user includes, or macro bodies enter the generated shader.
    headers={'stdio.h','cuda_runtime.h','c10/cuda/CUDAException.h'}
    guards=set()
    lines=text.split('\n')
    while lines and (not lines[0].strip() or lines[0].lstrip().startswith('#')):
        line=lines.pop(0).strip()
        if not line:
            continue
        include=re.fullmatch(r'#include[ \t]+<([^>]+)>',line)
        if include:
            require(include[1] in headers)
            headers.remove(include[1])
            continue
        define=re.fullmatch(r'#define[ \t]+('+_ID+r')\(('+_ID+r')\)[ \t]+(.+)',line)
        require(define)
        name,arg,body=define.groups()
        require(name not in guards)
        if name=='CHECK_INPUT':
            require(guards=={'CHECK_CUDA','CHECK_CONTIGUOUS'})
            test=Tokens(body)
            test.expect('CHECK_CUDA','(',arg,')',';','CHECK_CONTIGUOUS','(',arg,')')
        else:
            require(name in ('CHECK_CUDA','CHECK_CONTIGUOUS'))
            check=re.fullmatch(r'(.+)"[ a-zA-Z0-9_.:-]*"\s*\)',body)
            require(check)
            test=Tokens(check[1])
            test.expect('TORCH_CHECK','(',arg,'.')
            if name=='CHECK_CUDA':
                test.expect('device','(',')','.','is_cuda','(',')')
            else:
                test.expect('is_contiguous','(',')')
            test.expect(',','#',arg)
        require(not test.tokens)
        guards.add(name)
    require(not guards or 'CHECK_INPUT' in guards)
    return '\n'.join(lines).strip(),bool(guards)


def _signature(t):
    t.expect('torch','::','Tensor')
    name=t.word()
    t.expect('(')
    out=None
    if not t.accept('const'):
        t.expect('torch','::','Tensor')
        out=t.word()
        t.expect(',','const')
    t.expect('torch','::','Tensor','&')
    src=t.word()
    t.expect(')')
    require(len({src,out,name})==3)
    return name,out,src


def _ceiling(prefix):
    if not prefix.strip():
        return None
    t=Tokens(prefix)
    t.expect('inline','unsigned','int')
    helper=t.word()
    t.expect('(','unsigned','int')
    a=t.word()
    t.expect(',','unsigned','int')
    b=t.word()
    t.expect(')','{','return','(',a,'+',b,'-','1',')','/',b,';','}')
    require(not t.tokens and len({a,b,helper})==3)
    return helper


def _check_output(t,out,src):
    if not t.accept('TORCH_CHECK'):
        return
    t.expect('(')
    join=None
    for field in ('sizes','device','scalar_type'):
        if field!='sizes':
            op=t.take()
            require(op in ('&','|') and join in (None,op))
            t.expect(op)
            join=op
        t.expect('(',out,'.',field,'(',')','=','=',src,'.',field,'(',')',')')
    t.expect(')',';')


def resolve_pair(cpp,cu,functions):
    # Both exported names, their argument order and the entire call chain
    # must be present. There are no host-side side effects beyond the store.
    decl=Tokens(cpp)
    specs=[]
    for _ in range(2):
        specs.append(_signature(decl))
        decl.expect(';')
    require(not decl.tokens and all(type(v) is str for v in functions))
    require(len(set(functions))==2 and set(functions)=={s[0] for s in specs})
    text,checked=_preamble(cu)
    start=re.search(r'\b__global__\s+void\s+('+_ID+r')\s*\(',text)
    require(start)
    kernel=start[1]
    helper=_ceiling(text[:start.start()])
    entry=re.search(r'\btorch\s*::\s*Tensor\b',text)
    require(entry and entry.start()>start.start())
    device='extern "C" '+text[start.start():entry.start()].strip()
    host=Tokens(text[entry.start():])
    worker,out,src=_signature(host)
    require(out and (worker,out,src) in specs)
    host.expect('{')
    if checked:
        host.expect('CHECK_INPUT','(',src,')',';')
    host.accept('const')
    host.expect('int')
    count=host.word()
    host.expect('=',src,'.','numel','(',')',';')
    _check_output(host,out,src)
    host.accept('const')
    host.expect('int')
    threads=host.word()
    host.expect('=')
    literal=host.take()
    require(re.fullmatch(r'[1-9][0-9]{0,3}',literal) and int(literal)<=1024)
    block=int(literal)
    host.expect(';',kernel,'<<<')
    if helper:
        host.expect(helper,'(',count,',',threads,')')
    else:
        host.expect('(',count,'+',threads,'-','1',')','/',threads)
    host.expect(',',threads,'>>>','(')
    require(host.tokens and host.tokens[-1] in (src,out))
    slot=int(host.tokens[-1]!=out)
    plan=lower(device,kernel,output_slot=slot)
    require(plan and plan.bound and not plan.tile and not plan.dynamic_shared and not plan.layouts
            and len(plan.args)==3 and plan.args[-1]=='size' and plan.output==slot)
    prepare=_arguments(host,[(src,'read')],out,plan.args,count)
    host.expect(')',';')
    if host.accept('C10_CUDA_KERNEL_LAUNCH_CHECK'):
        host.expect('(',')',';')
    host.expect('return',out,';','}')
    public,unused,arg=_signature(host)
    require(unused is None and (public,None,arg) in specs)
    host.expect('{')
    if checked:
        host.expect('CHECK_INPUT','(',arg,')',';')
    dst=host.output()
    host.expect('empty_like','(',arg,')',';',worker,'(',dst,',',arg,')',';','return',dst,';','}')
    names={public,worker,kernel,helper}
    require(not host.tokens and len(names)==4 and names.isdisjoint({count,threads,src,out,arg,dst})
            and len({count,threads,src,out})==4 and dst!=arg)

    def execute(x,y=None,*,allocate=False):
        from .cuda_launch import launch
        first,pack=prepare((x,))
        n=first.numel()
        require(0<n<2**31-block)
        if allocate:
            y=torch.empty_like(first)
        # Check every property even when the source checks only one.
        require(isinstance(y,torch.Tensor) and y.device==first.device and y.dtype==first.dtype
                and y.shape==first.shape and y.layout==torch.strided and y.is_contiguous()
                and not y.is_neg() and not y.requires_grad)
        launch(plan,((n+block-1)//block,),(block,),pack(y),0,None)
        record('cpp_extension/generated')
        record('cpp_extension/allocate' if allocate else 'cpp_extension/out')
        return y

    return SimpleNamespace(**{public:lambda x:execute(x,allocate=True),worker:lambda y,x:execute(x,y)})
