import unittest
from collections import Counter
from unittest.mock import patch

import torch

from metalport.placement import Placement
from metalport.runtime import Unsupported


class Pinning(unittest.TestCase):
    def test_device_guards(self):
        mode=Placement('mps',Counter())
        x=torch.ones(3)
        with mode:
            for f in (lambda:x.pin_memory('cuda:1'),lambda:x.is_pinned('cuda:1'),
                      lambda:torch.empty(3,device='cuda',pin_memory=True)):
                with self.assertRaises(Unsupported):
                    f()
            self.assertFalse(x.is_pinned('cuda'))
            self.assertEqual(torch.empty(3,pin_memory=False).device.type,'cpu')

    def test_refuse_pageable_result(self):
        mode=Placement('mps',Counter())
        x=torch.ones(3)
        with patch('torch.empty',return_value=x):
            with self.assertRaises(Unsupported):
                mode._pin(torch.Tensor.pin_memory,(x,),{})
        mode._pin_verified=True
        with self.assertRaises(Unsupported):
            mode._pin(lambda **kw:x,(),dict(pin_memory=True))
