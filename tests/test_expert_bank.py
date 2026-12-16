import unittest

import torch
from torch import nn

from metalport.experts import ExpertBank, load_expert_block
from metalport.runtime import Unsupported, session


class Routed(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(3)
        self.layers = nn.ModuleList([nn.Linear(3, 2, bias=False) for _ in range(4)])

    def forward(self, x, i):
        return self.layers[i](self.norm(x))


class ExpertTests(unittest.TestCase):
    def setUp(self):
        with torch.device('meta'):
            self.template = Routed().eval()
        self.data = {i: {'weight': torch.arange(6).reshape(2, 3).float()+i} for i in range(4)}
        self.reads = []

    def reader(self, i):
        self.reads.append(i)
        return self.data[i]

    def bank(self, **kw):
        opts = dict(capacity=2, device='cpu', dtype=torch.float32)
        opts.update(kw)
        return ExpertBank(self.template.layers, self.reader, **opts)

    def check_device(self, device):
        state = {'b.norm.weight': torch.ones(3), 'b.norm.bias': torch.ones(3)}
        x = torch.tensor([[1., 3., 2.]], device=device)
        with session(device):
            block = load_expert_block(self.template, state.__getitem__, 'b.', device, torch.float32,
                                      path='layers', read_expert=self.reader, capacity=2)
            self.assertIsInstance(self.template.layers, nn.ModuleList)
            self.assertTrue(all(p.is_meta for p in self.template.parameters()))
            bank = block.layers
            self.assertFalse(self.reads)
            self.assertEqual(len(bank), 4)
            old = bank[0]
            for i in (0, 1, 0, 3, 2):
                expected = nn.functional.linear(block.norm(x).cpu(), self.data[i]['weight'])
                y = block(x, i)
                self.assertEqual(y.device.type, device)
                torch.testing.assert_close(y.cpu(), expected)
            self.assertEqual(bank.resident, (3, 2))
            self.assertEqual(bank.resident_bytes, 48)
            old(x)
            self.assertEqual(self.reads, [0, 1, 3, 2, 0])
            self.assertEqual((bank.hits, bank.misses, bank.evictions, bank.peak), (1, 5, 3, 2))
            bank.clear()
            self.assertEqual(bank.resident_bytes, 0)
            self.data[0] = {'weight': torch.ones(2, 3, dtype=torch.float8_e4m3fn),
                            's': torch.tensor([[2., 3.]])}
            fp = self.bank(device=device, fp8_specs={'weight': ('s', 'block', 2)})
            torch.testing.assert_close(fp[0](x).cpu(), torch.full((1, 2), 14.))
            self.data[1] = {'weight': self.data[0]['weight']}
            with self.assertRaises(Unsupported):
                fp[1](x)
            self.assertEqual(fp.resident, (0,))

    def test_cpu(self):
        self.check_device('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(), 'MPS required')
    def test_mps(self):
        self.check_device('mps')

    def test_invalid_templates(self):
        for n in (0, 5, 1.5, True):
            with self.assertRaises(Unsupported):
                self.bank(capacity=n)
        with self.assertRaises(Unsupported):
            self.bank(fp8_specs={'missing': ('s', 'block', 2)})
        with self.assertRaises(Unsupported):
            self.bank(dtype=torch.float64)
        self.template.layers[1].train()
        with self.assertRaises(Unsupported):
            self.bank()
        self.template.eval()
        self.template.layers[2].register_buffer('hidden', torch.ones(1), persistent=False)
        with self.assertRaises(Unsupported):
            self.bank()

    def test_no_incomplete_state_or_training(self):
        bank = self.bank()
        for f in (bank.state_dict, lambda: bank.load_state_dict({}), bank.train, bank.cpu,
                  lambda: bank[1](torch.ones(1, 3))):
            with self.assertRaises(Unsupported):
                f()
        with torch.inference_mode():
            for i in (-1, True, 4, 1.0):
                with self.assertRaises(IndexError):
                    bank[i]
            with self.assertRaises(Unsupported):
                bank[1](torch.ones(1, 3, dtype=torch.float16))
        self.assertFalse(self.reads)

    @torch.inference_mode()
    def test_miss_and_failure_never_reuse_another_route(self):
        bank = self.bank(capacity=1)
        x = torch.ones(1, 3)
        bank[0](x)
        del self.data[1]
        for _ in range(2):
            with self.assertRaisesRegex(Unsupported, 'expert 1'):
                bank[1](x)
            self.assertFalse(bank.resident)
        self.data[1] = {'weight': torch.ones(1, 2)}
        with self.assertRaises(ValueError):
            bank[1](x)
        self.data[1] = {'weight': torch.ones(2, 3)}
        with self.assertRaises(RuntimeError):
            bank[1](torch.ones(2, 4))
        self.assertFalse(bank.resident)
        torch.testing.assert_close(bank[1](x), torch.full((1, 2), 3.))
        self.assertEqual(self.reads, [0, 1, 1, 1, 1, 1])
