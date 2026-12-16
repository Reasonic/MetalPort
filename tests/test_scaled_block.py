import unittest
import torch
from torch import nn

from metalport.diffusion import load_block
from metalport.runtime import session, Unsupported


class ScaledBlock(unittest.TestCase):
    def setUp(self):
        with torch.device('meta'):
            self.model = nn.Sequential(nn.Linear(5, 3, bias=False)).eval()
            self.model[0].register_buffer('cache', torch.empty(2, 4), persistent=False)
            self.model.register_buffer('pos', torch.empty(2, dtype=torch.int32), persistent=False)
            self.model.register_buffer('fixed', torch.empty(1))
        self.keys = ('0.cache', 'pos')
        self.spec = {'0.weight': ('factor', 'block', 4)}
        self.state = {'src.0.weight': torch.arange(15).view(3, 5).to(torch.float8_e4m3fn),
                      'src.factor': torch.tensor([[0.25, 0.5]]), 'src.fixed': torch.tensor([9.])}

    def load(self, device, spec, buffers):
        return load_block(self.model, self.state.__getitem__, 'src.', device, torch.float32,
                          fp8_specs=spec, zero_buffers=buffers)

    def check(self, device):
        with session(device):
            for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                self.state['src.0.weight'] = torch.arange(15).view(3, 5).to(dtype)
                net = self.load(device, self.spec, self.keys)
                expected = self.state['src.0.weight'].float()*torch.tensor([.25]*4+[.5])
                torch.testing.assert_close(net[0].weight.cpu(), expected, atol=0, rtol=0)
                self.assertEqual(net[0].weight.device.type, device)
                self.assertTrue(all(t.device.type == device for t in net.buffers()))
                self.assertEqual(net.fixed.item(), 9)
                self.assertEqual(net.pos.dtype, torch.int32)
                self.assertEqual(net.pos.sum().item(), 0)
                self.assertEqual(set(net.state_dict()), {'0.weight', 'fixed'})
                net[0].cache.fill_(3)
                fresh = self.load(device, self.spec, self.keys)
                self.assertEqual(fresh[0].cache.sum().item(), 0)
                self.assertTrue(all(t.is_meta for t in self.model.buffers()))

    def test_cpu(self):
        self.check('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(), 'MPS required')
    def test_mps(self):
        self.check('mps')

    def test_invalid(self):
        with session('cpu'):
            for spec in (None, {}, {'typo': ('factor', 'block', 4)},
                         {'0.weight': ('fixed', 'block', 4)}, {'0.weight': ('factor',)},
                         {'0.weight': ('factor', 'block', 2)}):
                with self.assertRaises(Unsupported):
                    self.load('cpu', spec, self.keys)
            for buffers in ((), ('0.cache',), 'pos', ('pos', 'pos'), self.keys+('fixed',),
                            self.keys+('0.weight',), self.keys+('extra',)):
                with self.assertRaises(Unsupported):
                    self.load('cpu', self.spec, buffers)
            self.state['src.factor'].fill_(float('nan'))
            with self.assertRaises(Unsupported):
                self.load('cpu', self.spec, self.keys)
