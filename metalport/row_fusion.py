"""Emit a bounded straight-line Metal program from verified per-lane steps."""
from functools import lru_cache
import torch


@lru_cache(maxsize=32)
def shader(dtype,sources,steps,result,*,vector=False):
    if len(sources)>8 or len(steps)>32:
        return None
    typ={torch.float32:'float',torch.float16:'half',torch.bfloat16:'bfloat'}[dtype]
    args=[f'device {typ} *out']+[f'device const {typ} *a{i}' for i in range(len(sources))]
    args.append('uint i [[thread_position_in_grid]]')
    code=['#include <metal_stdlib>', 'using namespace metal;',
          'kernel void compute('+','.join(args)+') {']
    # The generated text contains no identifiers, expressions or types from a caller.
    # Force rounding after each operation, including low precision intermediates.
    ops={'mul':'*','add':'+','sub':'-','maximum':'<','minimum':'>'}
    functions={'sin':'precise::sin','cos':'precise::cos','abs':'abs','exp':'precise::exp',
               'log':'precise::log','sqrt':'precise::sqrt','floor':'floor','ceil':'ceil',
               'log2':'precise::log2','exp2':'precise::exp2','floor':'floor','ceil':'ceil',
               'log2':'precise::log2','exp2':'precise::exp2','floor':'floor','ceil':'ceil',
               'log2':'precise::log2','exp2':'precise::exp2'}
    for idx,(op,*args) in enumerate(steps):
        if op=='load':
            value=f'a{sources.index(args[0])}[i]'
        elif vector and (op=='float' or op in functions) and dtype==torch.float32:
            if len(args)!=1 or args[0][0]!='tensor' or type(args[0][1]) is not int or not 0<=args[0][1]<idx:
                return None
            value=f'v{args[0][1]}'
            if op!='float':
                value=f'{functions[op]}({value})'
        elif op in ops:
            terms=[]
            for kind,arg in args:
                if kind=='scalar' and type(arg) in (int,float) and -128<=arg<=128 and (int(arg)==arg or
                        vector and int(256*arg)==256*arg):
                    terms.append(f'{float(arg):.8f}f')
                elif kind=='tensor' and type(arg) is int and 0<=arg<idx:
                    terms.append(f'float(v{arg})')
                else:
                    return None
            x,y=terms
            value=f'{x} {ops[op]} {y}'
            if op in ('maximum','minimum'):
                if args[1][0]!='scalar':
                    return None
                value=f'({value} ? {y} : {x})'
        else:
            return None
        code.append(f'volatile {typ} v{idx}={typ}({value});')
    if type(result) is not int or not 0<=result<len(steps):
        return None
    code.extend([f'out[i]=v{result};','}'])
    return torch.mps.compile_shader('\n'.join(code)).compute


@lru_cache(maxsize=32)
def packed_shader(dtype,layout,steps,outputs,*,pitched=False):
    """Fuse contiguous plain or packed rows. Each lane owns one column in both halves."""
    if len(layout)>12 or len(steps)>48:
        return None
    typ={torch.float32:'float',torch.float16:'half',torch.bfloat16:'bfloat'}[dtype]
    slots={key:(slot,packed) for key,slot,packed in layout}
    nargs=max(slot for _,slot,_ in layout)+1
    args=[f'device {typ} *a{i}' for i in range(nargs)]
    if pitched:
        if nargs>8 or any(packed for _,_,packed in layout):
            return None
        for i in range(nargs):
            args.extend([f'constant uint &pitch{i}',f'constant uint &origin{i}'])
    args.extend(['constant uint &width','uint i [[thread_position_in_grid]]'])
    code=['#include <metal_stdlib>', 'using namespace metal;',
          'kernel void compute('+','.join(args)+') {',
          'uint base=i+(i/width)*width;']

    def address(key):
        slot,packed=slots[key.removesuffix('#')]
        index=('base+width' if key.endswith('#') else 'base') if packed else 'i'
        if pitched:
            index=f'origin{slot}+(i/width)*pitch{slot}+i%width'
        return f'a{slot}[{index}]'

    # Preserve load, promotion and cast boundaries. Unsupported operands are
    # evaluated by the existing staged tensor path instead of guessing a type.
    types=[]
    arithmetic={'mul':'*','add':'+','sub':'-'}
    for i,(op,*args) in enumerate(steps):
        if op=='load':
            kind=typ
            value=address(args[0])
        elif op in ('float','cast','sigmoid','tanh','exp','neg'):
            if not all(tag=='tensor' and type(v) is int and 0<=v<i for tag,v in args):
                return None
            src=args[0][1]
            kind=types[args[1][1]] if op=='cast' else 'float'
            value=f'v{src}'
            if op in ('tanh','sigmoid','exp','neg'):
                if types[src]!='float' or len(args)!=1:
                    return None
                if op=='sigmoid':
                    value=f'1.0f / (1.0f + precise::exp(-v{src}))'
                elif op=='neg':
                    value=f'-v{src}'
                else:
                    value=f'precise::{op}(v{src})'
        elif op in arithmetic:
            terms=[]
            kind=typ
            for tag,v in args:
                if tag=='tensor' and type(v) is int and 0<=v<i:
                    terms.append(f'float(v{v})')
                    if types[v]=='float':
                        kind='float'
                elif tag=='scalar' and type(v) in (float,int) and -128<=v<=128 and v==int(v):
                    terms.append(f'{float(v):.1f}f')
                elif tag=='scalar' and type(v) is float and 1e-37<=abs(v)<=128:
                    terms.append(f'{v:.17e}f')
                else:
                    return None
            value=f'{terms[0]} {arithmetic[op]} {terms[1]}'
        else:
            return None
        types.append(kind)
        code.append(f'volatile {kind} v{i}={kind}({value});')
    for key,result,_ in outputs:
        if type(result) is not int or not 0<=result<len(steps):
            return None
        code.append(f'{address(key)}={typ}(v{result});')
    code.append('}')
    return torch.mps.compile_shader('\n'.join(code)).compute
