"""Negative controls on the exact v0.20 checkout."""
import ast
import json
import sys
import torch
import metalport
from pathlib import Path
from metalport.compiler import cuda, use_compiler, compile_attention, compile_triton, TritonKernel
from metalport.compiler.extension import resolve
from metalport.compat import transform
from warp import HERE, OUT, reject, source

assert Path(metalport.__file__).resolve().parent==Path('.cache/round123/before/metalport').resolve()
rows={}
with use_compiler():
    for filename,name in [('compact','compact'),('vote','votes'),('split','split')]:
        rows[name]=reject(lambda:cuda(source(filename),name))
    programs=json.loads(Path(sys.argv[1]).read_bytes())
    for i,p in enumerate(programs):
        if p['args'][0][1]=='*bf16':
            rows['bf16_'+str(i)]=reject(lambda:TritonKernel(p))
        else:
            TritonKernel(p)
    for name in ('MTPSharedHeadRMSNormKernel','FusedMTPInputRMSNormKernel'):
        rows[name]=reject(lambda:compile_triton(sys.argv[2],name+'.kernel',command=['unused']))
    cpp,cu=[ast.literal_eval(n.value) for n in ast.parse((HERE/'paired123.py').read_text()).body[1:3]]
    rows['dispatch']=reject(lambda:resolve(cpp,cu,['split_features'],{}))
    from metalport.extension_ops import load
    rows['headers']=reject(lambda:load('features123',[HERE/'bind.cpp',HERE/'project.cu'],
                                       extra_cuda_cflags=['-DGAIN=0.125f','-DTHREADS=128']))
    _,events=transform(HERE/'exchange123.py')
    assert not any(e['kind']=='adapter' and 'CuPy' in e['action'] for e in events)
    rows['exchange']='Import not routed'
    bias=torch.randn(4,17)
    idx=torch.arange(31,dtype=torch.int32)
    rows['relative']=reject(lambda:compile_attention(lambda s,b,h,i,j:s+bias[h,idx[((j-i)//3)%31]]))
print(rows)
(OUT/'before.json').write_text(json.dumps(rows,indent=2)+'\n')
