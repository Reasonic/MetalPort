import unittest
import torch

from metalport.gguf_blocks import adapter,unpack
from metalport.runtime import session,Unsupported


class GGUFBlocks(unittest.TestCase):
    def test_reject_cpu_and_foreign(self):
        def foreign(t):
            return t
        self.assertIs(adapter(foreign),foreign)
        with self.assertRaises(Unsupported):
            unpack(torch.zeros((1,144),dtype=torch.uint8),'Q4_K')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_reject_shapes(self):
        with session('mps'):
            t=torch.zeros((2,144),dtype=torch.uint8,device='mps')
            for arg,kind in ((t[:,1:],'Q4_K'),(t.float(),'Q4_K'),(t.T,'Q4_K'),(t[:0],'Q4_K'),
                             (t,'Q5_K'),(t,'Q6_K'),(t.reshape(4,72),'Q4_K')):
                with self.assertRaises(Unsupported):
                    unpack(arg,kind)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_signed_scales_offset_and_batches(self):
        # Build the eight 6-bit scale and min fields from their numerical
        # values so the reference need not parse the packed byte layout.
        scales=[0,1,14,26,63,19,35,48]
        minima=[63,48,17,32,1,2,58,19]
        with session('mps'):
            for tag,width in [('Q4_K',144),('Q5_K',176)]:
                packed=torch.zeros(6,width,dtype=torch.uint8)
                params=torch.tensor([[-.03125,.015625],[.0625,-.125],[.5,.25]]*2,dtype=torch.float16)
                packed[:,:4]=params.view(torch.uint8)
                for j in range(4):
                    packed[:,4+j]=scales[j]+((scales[4+j]//16)<<6)
                    packed[:,8+j]=minima[j]+((minima[4+j]//16)<<6)
                    packed[:,12+j]=scales[4+j]%16+((minima[4+j]%16)<<4)
                values=torch.arange(6*256).reshape(6,8,32)
                values=(values*7+values//32)%32
                if width==144:
                    values%=16
                else:
                    for i in range(8):
                        packed[:,16:48]|=((values[:,i]//16)<<i).byte()
                low=values%16
                packed[:,-128:]=(low[:,::2]+low[:,1::2]*16).reshape(6,-1).byte()
                ref=(params[:,0:1]*torch.tensor(scales))[:,:,None]*values
                ref-=(params[:,1:]*torch.tensor(minima))[:,:,None]
                src=torch.cat((torch.tensor([71],dtype=torch.uint8),packed.flatten())).to('mps')
                view=src[1:].view(3,2*width)
                out=unpack(view,tag)
                self.assertTrue(out.is_mps and out.dtype==torch.float16)
                torch.testing.assert_close(out.cpu(),ref.reshape(3,512),rtol=0,atol=0)


class GGUFVersions(unittest.TestCase):
    def test_guarded_release(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import sys
        def helper(x):
            return x
        fake=SimpleNamespace(dequantize_gguf_tensor=helper,GGUFParameter=torch.Tensor)
        version=SimpleNamespace(__version__='0.37.1')
        with patch.dict(sys.modules,{'diffusers':version,'diffusers.quantizers.gguf.utils':fake}):
            for v in ('0.35.2','0.37.1'):
                version.__version__=v
                target=adapter(helper)
                self.assertIsNot(target,helper)
                x=torch.zeros(1)
                self.assertIs(target(x),x)
                foreign=lambda x:x
                self.assertIs(adapter(foreign),foreign)
            for v in ('0.37.0','0.37.1.dev0',None):
                version.__version__=v
                self.assertIs(adapter(helper),helper)
