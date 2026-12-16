"""One flag before a recurrence, one within it and a separate post-loop branch."""
from validation.round91.fixtures import TRITON as BASE

TRITON=(BASE.replace('STEPS:tl.constexpr','STEPS:tl.constexpr,NEG:tl.constexpr,DECAY:tl.constexpr')
        .replace('    r=v','''    if NEG:
        r=v*-1.
    else:
        r=v''')
        .replace('        r=r*0.5+v','''        if DECAY:
            r=r*0.5+v
        else:
            r=r*0.25-v''')
        .replace('END:tl.constexpr','END:tl.constexpr,RESIDUAL:tl.constexpr')
        .replace('    tl.store(y+i,a','''    if RESIDUAL:
        a=a+v
    else:
        a=a*0.5
    tl.store(y+i,a'''))
