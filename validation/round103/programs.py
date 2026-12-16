"""Deterministic paired programs with independently chosen arithmetic and tails."""
import random
from validation.round97.fixtures import DECL,SOURCES,wrapper

NAMES=('sin','cos','exp','sqrt','log','abs')
SEED=103731


def programs():
    r=random.Random(SEED)
    for i in range(24):
        ops=[NAMES[i%6]]
        ops.extend(r.sample(NAMES,1+i%3))
        yield tuple(ops),r.choice((.125,.375,.625,.875)),r.choice((.1875,.3125,.4375,.5625))


def expressions(index,spec):
    ops,alpha,beta=spec
    raw=SOURCES['residual']
    code=raw.split('    const float delta')[0].replace('residual',f'job{index}')
    code+='    float w0=a[i]*factor-b[i]*cutoff;\n'
    triton=f"""@triton.jit
def job{index}(a,b,y,n,B:tl.constexpr):
    o=tl.program_id(0)*B+tl.arange(0,B)
    live=o<n
    x=tl.load(a+o,mask=live,other=0)
    z=tl.load(b+o,mask=live,other=0)
    w0=x*{alpha}-z*{beta}
"""
    for j,op in enumerate(ops):
        # Keep log and sqrt positive and avoid cancellation at zero.
        c='fabsf' if op=='abs' else op+'f'
        src=f'w{j}'
        arg=f'fabsf({src})+0.125f' if op in ('log','sqrt') else src+'*0.375f'
        tir=f'tl.abs({src})+0.125' if op in ('log','sqrt') else src+'*0.375'
        code+=f'    float w{j+1}={c}({arg})+a[i]*0.0625f;\n'
        triton+=f'    w{j+1}=tl.{op}({tir})+x*0.0625\n'
    code+=f'    y[i]=w{len(ops)};\n}}'
    triton+=f'    tl.store(y+o,w{len(ops)},mask=live)\n'
    inline=wrapper('residual').replace(raw,code).replace('residual<<<',f'job{index}<<<')
    return code,inline,triton
