from validation.round44.fixtures import REVERSE,EDGE,CPP,CU
from validation.round46.fixtures import SUM,DOT
from validation.round47.fixtures import DECL,COMPACT


def dynamic(text):
    for name,size in [('cache',256),('buf',64),('sums',128),('tile',64)]:
        text=text.replace(f'__shared__ float {name}[{size}]',f'extern __shared__ float {name}[]')
    return text


SOURCES={name:dynamic(text) for name,text in
         [('blocks',SUM),('dotpair',DOT),('reflect',REVERSE),('edge',EDGE)]}
WRAPPER=dynamic(COMPACT).replace('groups,threads>>>','groups,threads,threads*sizeof(float)>>>')
POINT=dynamic(CU).replace('64,64>>>','64,64,64*sizeof(float)>>>')
