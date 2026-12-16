"""Three CUDA functions sharing a source module, with independent ABIs."""
from validation.round92.fixtures import SOURCES as OLD, wrapper as original, DECL

SOURCES={}
for key,src in OLD.items():
    params='const float* a,float cutoff,float* y,const float* b,float factor,'
    target='const float* a,const float cutoff,float* y,const float* b,const float factor'
    if key=='residual':
        new='const int n,'+target
    elif key=='shrink':
        new=target.replace('float* y','const int n,float* y')
    else:
        new=target+',const int w,const int h'
    SOURCES[key]=src.replace(params+('int w,int h' if key=='plane' else 'int n'),new)

CODE='\n'.join(SOURCES.values())


def wrapper(key):
    text=original(key).replace(OLD[key],SOURCES[key])
    if key=='plane':
        return text
    text=text.replace(',gain,n);',',gain);')
    return text.replace('>>>(','>>>(n,') if key=='residual' else text.replace(',limit,out.',',limit,n,out.')


def caller():
    return ('import cupy as cp\n'
            f'module=cp.RawModule(code={CODE!r},options=("--std=c++17",))\n'+
            ''.join(f'{k}=module.get_function("{k}")\n' for k in SOURCES))


def units():
    return [wrapper(key).replace('blend','apply_'+key) for key in SOURCES]
