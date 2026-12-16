import json
from pathlib import Path
import sys
import tempfile
import torch
import metalport
from metalport.compiler import use_compiler
from metalport.extension_ops import load
from kernels import HERE, OUT, rejected


def main():
    sys.path.insert(0,str(HERE))
    with use_compiler(), metalport.enable('mps',root=HERE) as active, tempfile.TemporaryDirectory() as tmp:
        import extension121 as e
        cpp,cu=Path(tmp)/'wrapper.cpp',Path(tmp)/'ops.cu'
        cpp.write_text(e.cpp+'\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {m.def("evaluate", &pipeline);}')
        cu.write_text(e.cu.replace('    int n=x.numel();','    if (reps < 0) return x;\n    int n=x.numel();'))
        module=load('file_pair',[cu,cpp])
        second=Path(tmp)/'second.cu'
        second.write_text(e.cu.replace('pipeline','alt').replace('repeat_poly','other').replace('scatter_back','reverse'))
        cpp.write_text(e.cpp+e.cpp.replace('pipeline','alt')+
                       '\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {m.def("one",&pipeline); m.def("two",&alt);}')
        pair=load('three_files',[cu,cpp,second],extra_cuda_cflags=['--std=c++17'])
        rows=[]
        for n in (1,67,2591):
            x=torch.linspace(-1,1,n)
            t=x.to('mps')
            for reps in (0,1,17):
                ref=x
                for _ in range(reps):
                    ref=(ref*ref+.375)*.25
                ref=ref.flip(0)
                for op in (e.ops.pipeline,module.evaluate,pair.one,pair.two):
                    y=op(t,.375,reps)
                    torch.testing.assert_close(y.cpu(),ref,atol=1e-6,rtol=1e-6)
                    rows.append(dict(n=n,reps=reps,max_abs=float((ref-y.cpu()).abs().max())))
            assert module.evaluate(t,.5,-1) is t
            assert torch.equal(t.cpu(),x)
        from metalport.compiler.extension import resolve
        bad=resolve(e.cpp,e.cu.replace('tmp.data_ptr<float>()','x.data_ptr<float>()'),['pipeline'],{})
        rejected(lambda:bad.pipeline(t,.375,1),'overwrite')
        rejected(lambda:resolve(e.cpp,e.cu.replace('return y;', 'return torch::empty_like(y);'),['pipeline'],{}).pipeline(t,.375,1),'Uninitialized')
        print(active.counts)
        assert active.counts['compiler/llvm_metal']==74
        (OUT/'extensions.json').write_text(json.dumps(dict(rows=rows,counts=active.counts),indent=2)+'\n')


if __name__=='__main__':
    main()
