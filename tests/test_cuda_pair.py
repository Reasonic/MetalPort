import importlib.util
import unittest
import torch
from metalport.extension_ops import load_inline
from metalport.runtime import session,Unsupported

CPP='''torch::Tensor write(torch::Tensor dest, const torch::Tensor& src);
torch::Tensor apply(const torch::Tensor& x);'''
CU='''__global__ void shift(float* input, float* result, int count) {
    int k=blockDim.x*blockIdx.x+threadIdx.x;
    if(k<count) result[k]=input[k]+2.0f/4.0f;
}
torch::Tensor write(torch::Tensor dest, const torch::Tensor& src) {
    int n=src.numel();
    const int lanes=128;
    shift<<<(n+lanes-1)/lanes,lanes>>>(src.data_ptr<float>(),dest.data_ptr<float>(),n);
    return dest;
}
torch::Tensor apply(const torch::Tensor& x) {
    auto y=torch::empty_like(x);
    write(y,x);
    return y;
}'''


def bind(cu=CU,cpp=CPP,functions=('write','apply')):
    return load_inline('pair',cpp,cu,functions=list(functions))


@unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional CUDA parser')
class Pair(unittest.TestCase):
    def test_named_exports(self):
        for order in (['apply','write'],['write','apply']):
            module=bind(functions=order)
            self.assertEqual(set(vars(module)),set(order))
        for names in (['apply','apply'],['write','other'],['apply']):
            with self.assertRaises(Unsupported):
                bind(functions=names)

    def test_call_chain(self):
        for old,new in [('write(y,x)','write(x,y)'),('write(y,x)','other(y,x)'),
                        ('return dest','return src'),('return y','return x'),
                        ('empty_like(x)','empty_like(y)'),('src.numel','dest.numel'),
                        ('n+lanes-1','n+lanes-2'),('128','0'),('128','1025'),
                        ('src.data_ptr','dest.data_ptr'),('result[k]=','input[k]='),
                        ('input[k]+','result[k]+'),('result[k]=','result[k+1]='),
                        ('2.0f/4.0f','2.0f/0.0f'),('2.0f/4.0f','2.0f/input[k]'),
                        ('4.0f','4.0'),('int n','int src'),('return dest','x.zero_(); return dest')]:
            with self.subTest(new=new),self.assertRaises(Unsupported):
                bind(CU.replace(old,new))

    def test_preamble(self):
        self.assertTrue(callable(bind('#include <cuda_runtime.h>\n// π\n'+CU).apply))
        for start in ('#include <other.h>','#define shift other',
                      '#define CHECK_INPUT(x) x.zero_()', '#define CHECK_CUDA(x) TORCH_CHECK(true)',
                      'inline unsigned int ceil(unsigned int x,unsigned int y){return x/y;}',
                      '// comment\\','// comment??/', '/* hidden */'):
            with self.subTest(start=start),self.assertRaises(Unsupported):
                bind(start+'\n'+CU)
        with self.assertRaises(Unsupported):
            bind(cpp=CPP+'void extra();')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
    def test_identity_alias_and_offset(self):
        with session('mps'):
            module=bind()
            x=torch.arange(263,device='mps',dtype=torch.float32)[3:-3]
            before=x.clone()
            full=torch.full((261,),-2.,device='mps')
            out=full[2:-2]
            self.assertIs(module.write(out,x),out)
            torch.testing.assert_close(out,x+.5)
            torch.testing.assert_close(module.apply(x),out)
            self.assertTrue((full[:2]==-2.).all() and (full[-2:]==-2.).all())
            saved=full.clone()
            for dst,src in [(x,x),(out,x.half()),(out,x.cpu()),(full[:256],x),(None,x),(out,x[:-1])]:
                with self.assertRaises(Unsupported):
                    module.write(dst,src)
            self.assertTrue(torch.equal(full,saved) and torch.equal(x,before))
