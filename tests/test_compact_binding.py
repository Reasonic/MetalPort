import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch
from metalport.extension_ops import load_inline, load
from metalport.runtime import Unsupported, session
from validation.round47.fixtures import BINARY, COMPACT, DECL, DIRECT, FILES, UNBOUNDED


@unittest.skipUnless(importlib.util.find_spec('pycparser'), 'optional CUDA source parser')
class CompactBinding(unittest.TestCase):
    def test_prove_allocation_and_grid(self):
        for source, old, new in [
            (COMPACT,'x.numel()', 'x.size(0)'), (COMPACT,'threads = 256','threads = 128'),
            (COMPACT,'threads - 1','threads - 2'), (COMPACT,'/ threads','/ 128'),
            (COMPACT,'{groups}','{groups+1}'), (COMPACT,'{groups}','{n}'),
            (COMPACT,'{groups}','{groups,1}'), (COMPACT,'x.options()', 'torch::kFloat'),
            (COMPACT,'<<<groups','<<<n'), (COMPACT,'groups,threads','groups,128'),
            (COMPACT,'return y;', 'return x;'), (COMPACT,'int groups','int threads'),
            (COMPACT,'auto y','auto x'), (COMPACT,'auto y','auto n'),
            (COMPACT,'auto y','n++; auto y'), (COMPACT,'(), n);','());'),
            (UNBOUNDED,'v.data_ptr<float>()','v.data_ptr<float>(),n'),
        ]:
            self.assertIn(old,source)
            with self.assertRaises(Unsupported,msg=(old,new)):
                load_inline('test',DECL,source.replace(old,new),functions='partial')
        for bad in [DIRECT.replace('127','126',1),DIRECT.replace('<<<(length+127)','<<<(length+128)'),
                    DIRECT.replace('right.data_ptr','left.data_ptr'),DIRECT.replace('left.options','right.options')]:
            with self.assertRaises(Unsupported):
                load_inline('test',BINARY,bad,functions='product')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_result_shape_and_storage(self):
        with session('mps') as calls:
            fn=load_inline('test',DECL,COMPACT,functions='partial').partial
            data=torch.arange(517,dtype=torch.float32,device='mps')[1:].view(4,129)
            old=fn(data)
            self.assertEqual(tuple(old.shape),(3,))
            self.assertNotEqual(old.data_ptr(),data.data_ptr())
            ref=torch.arange(1,517,dtype=torch.float32)
            expected=torch.stack([a.sum() for a in ref.split(256)])
            second=fn(data)
            second.zero_()
            torch.testing.assert_close(old.cpu(),expected)
            for bad in [data.T,data.half(),data[:0],data.cpu()]:
                with self.assertRaises(Unsupported):
                    fn(bad)
            self.assertEqual(calls['cpp_extension/generated'],2)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_file_binding_reversed_sources(self):
        with session('mps'), tempfile.TemporaryDirectory() as folder:
            cpp,cu=Path(folder)/'one.cpp',Path(folder)/'two.cu'
            cpp.write_text(FILES)
            cu.write_text(UNBOUNDED)
            fn=load('test',[cu,cpp]).norm
            x=torch.arange(256,dtype=torch.float32,device='mps')
            with self.assertRaises(Unsupported):
                fn(x[:-1])
            torch.testing.assert_close(fn(x).cpu(),x.cpu().square().view(2,-1).sum(1))
