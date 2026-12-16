"""Lower checked row instructions to one Metal threadgroup per logical row."""
from functools import lru_cache

import torch

from .runtime import Unsupported,record

_BINARY={'add':'+','sub':'-','mul':'*','div':'/','eq':'==','lt':'<','gt':'>'}
_FUNCTIONS={'exp':'precise::exp','log':'precise::log','sqrt':'precise::sqrt','rsqrt':'precise::rsqrt',
            'maximum':'max','minimum':'min'}


class _Generator:
    def __init__(self,output):
        self.output=output
        self.code=[]
        self.next_id=0
        self.indirect=False
        self.bytes=0

    def emit(self,line):
        self.bytes+=len(line)
        if self.bytes>65536:
            raise Unsupported("Generated row shader exceeds code budget")
        self.code.append(line)

    def fresh(self):
        self.next_id+=1
        return f'v{self.next_id}'

    def combine(self,var,op,kind):
        # All threads reach each reduction. A second barrier prevents a
        # fast SIMD group from reusing scratch before the last reader.
        identity='0.f' if op=='sum' else ('-INFINITY' if op=='max' else
                                         ('2147483647' if kind=='int' else 'INFINITY'))
        scratch='si' if kind=='int' else 'sf'
        self.emit(f'''{var}=simd_{op}({var});
        if(vec==0) {scratch}[lane/32]={var};
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {var}=simd_{op}(vec<8 ? {scratch}[vec] : {identity});
        threadgroup_barrier(mem_flags::mem_threadgroup);''')

    def reduce(self,op,kind,expr):
        var=self.fresh()
        init='0.f' if op=='sum' else ('-INFINITY' if op in ('argmax','max') else
                                    ('2147483647' if kind=='int' else 'INFINITY'))
        merge='max' if op=='argmax' else op
        update=f'{var}+=candidate;' if op=='sum' else f'{var}={merge}({var},candidate);'
        self.emit(f'''{kind} {var}={init};
        for(int j=lane;j<block;j+=256) {{
            {kind} candidate={expr};
            {update}
        }}''')
        self.combine(var,merge,kind)
        if op=='argmax':
            idx=self.fresh()
            self.emit(f'''int {idx}=2147483647;
            for(int j=lane;j<block;j+=256)
                if(({expr})=={var}) {idx}=min({idx},j);''')
            self.combine(idx,'min','int')
            return 'int',idx,False
        return kind,var,False

    def checked_index(self,ref):
        self.indirect=True
        v=self.fresh()
        self.emit(f'''if(lane==0 && uint({ref})>=uint(width)) errors[row]=1;
        int {v}=clamp(int({ref}),0,width-1);''')
        return v

    def value(self,node,env):
        op,*args=node
        if op=='get':
            return env[args[0]]
        if op=='width':
            return 'int','width',False
        if op=='constant':
            x=args[0]
            if type(x) is int:
                return 'int',str(x),False
            return 'float','-INFINITY' if x==-float('inf') else f'{x:.9e}f',False
        if op=='column':
            return 'int','(start+j)',True
        if op=='mask':
            return 'bool','(start+j<width)',True
        if op=='load':
            pad='0.f' if args[1]==0 else '-INFINITY'
            return 'float',f'(start+j<width ? float(a{args[0]}[start+j]) : {pad})',True
        if op=='gather':
            idx=self.checked_index(env[args[1]][1])
            return 'float',f'float(a{args[0]}[{idx}])',False
        children=[self.value(child,env) for child in args]
        kind=children[0][0]
        operands=[v[1] for v in children]
        if sum(map(len,operands))>8192:
            raise Unsupported("Excessive row expression expansion")
        varying=any(v[2] for v in children)
        if op in ('min','max','sum','argmax'):
            return self.reduce(op,kind,operands[0])
        if op in _BINARY:
            expr=f'({operands[0]} {_BINARY[op]} {operands[1]})'
            if op in ('eq','lt','gt'):
                kind='bool'
        elif op=='where':
            kind=children[1][0]
            expr=f'({operands[0]} ? {operands[1]} : {operands[2]})'
        elif op=='neg':
            expr=f'(-({operands[0]}))'
        else:
            expr=f'{_FUNCTIONS[op]}({", ".join(operands)})'
        return kind,expr,varying

    def statements(self,program,env):
        for op,*args in program:
            if op=='loop':
                body,keys=args
                local=dict(env)
                for key in keys:
                    kind,v,_=env[key]
                    carry=self.fresh()
                    self.emit(f'{kind} {carry}={v};')
                    local[key]=env[key]=(kind,carry,False)
                self.emit('for(start=0;start<width;start+=block) {')
                self.statements(body,local)
                for key in keys:
                    self.emit(f'{env[key][1]}={local[key][1]};')
                self.emit('} start=0;')
            elif op=='barrier':
                self.emit('threadgroup_barrier(mem_flags::mem_device);')
            elif op=='set':
                kind,expr,varying=self.value(args[1],env)
                if not varying:
                    name=self.fresh()
                    self.emit(f'const {kind} {name}={expr};')
                    expr=name
                env[args[0]]=kind,expr,varying
            elif op=='store':
                _,expr,_=self.value(args[1],env)
                if args[0] is None:
                    self.emit(f'for(int j=lane;j<block && start+j<width;j+=256) dst[start+j]={self.output}({expr});')
                else:
                    idx=self.checked_index(env[args[0]][1])
                    self.emit(f'if(lane==0) dst[{idx}]={self.output}({expr});')


@lru_cache(maxsize=32)
def _build(program,dtypes,dest):
    kinds={torch.float32:'float',torch.float16:'half',torch.bfloat16:'bfloat'}
    gen=_Generator(kinds[dtypes[dest]])
    gen.statements(program,{})
    signature=[]
    init=[]
    for i,dtype in enumerate(dtypes):
        q='' if i==dest else 'const '
        slot='dst' if i==dest else f'a{i}'
        signature.extend([f'device {q}{kinds[dtype]} *b{i}',f'constant int &p{i}',f'constant int &o{i}'])
        init.append(f'device {q}{kinds[dtype]} *{slot}=b{i}+o{i}+row*p{i};')
    if gen.indirect:
        signature.append('device int *errors')
        init.append('if(lane==0) errors[row]=0;')
    signature.extend(['constant int &width','constant int &block','uint r [[threadgroup_position_in_grid]]',
                      'uint id [[thread_index_in_threadgroup]]'])
    code=['#include <metal_stdlib>','using namespace metal;','#pragma METAL fp math_mode(safe)',
          'kernel void rows('+', '.join(signature)+') {',
          'int lane=int(id), vec=lane%32, row=int(r), start=0;',
          'threadgroup float sf[8]; threadgroup int si[8];',*init,*gen.code,'}']
    return torch.mps.compile_shader('\n'.join(code)).rows,gen.indirect


def launch(program,data,dest,width,block):
    kernel,guard=_build(program,tuple(t.dtype for t in data),dest)
    out=data[dest]
    rows=out.size(0)
    args=[]
    for i,x in enumerate(data):
        if guard and i==dest:
            temp=x.new_empty(x.shape)
            x=temp
        pitch=x.stride(0)
        offset=x.storage_offset()
        args.extend((x.as_strided((offset+(rows-1)*pitch+width,),(1,),0),pitch,offset))
    if guard:
        errors=out.new_empty((rows,),dtype=torch.int32)
        args.append(errors)
    kernel(*args,width,block,threads=rows*256,group_size=256)
    if guard:
        if errors.any().item():
            raise Unsupported("Row reduction produced an out-of-bounds column")
        out.copy_(temp)
    record('triton.rows/program_metal')
