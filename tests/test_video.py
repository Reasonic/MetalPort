import unittest

import torch
from torch.nn import functional as F

from metalport.audit import inspect_source
from metalport.deform import ModulatedDeformConv2d, grid_reference
from metalport.runtime import Adapter, session
from metalport.warp import sample_flow
from upscale_video import windows


class Video(unittest.TestCase):
    def test_rewrite(self):
        source = "from mmcv.ops import ModulatedDeformConv2d, modulated_deform_conv2d as op"
        rows, result = inspect_source(source)
        self.assertEqual(rows[0]["kind"],"adapter")
        self.assertEqual(result,source.replace("mmcv.ops","metalport.deform"))
        mixed = "from mmcv.ops import ModulatedDeformConv2d, roi_align"
        self.assertEqual(inspect_source(mixed)[1],mixed)

    def test_shape_changing_deform(self):
        torch.manual_seed(12)
        op = ModulatedDeformConv2d(6,4,3,padding=1,stride=2,deform_groups=3,groups=2)
        x = torch.randn(2,6,9,11)
        offset = torch.zeros(2,54,5,6)
        mask = torch.ones(2,27,5,6)
        with session("cpu"):
            expected = F.conv2d(x,op.weight,op.bias,stride=2,padding=1,groups=2)
            torch.testing.assert_close(op(x,offset,mask),expected)
            offset.normal_()
            mask.uniform_()
            actual = op(x,offset,mask)
            with session("cpu", {"modulated_deform_conv2d":Adapter("grid",grid_reference)}):
                torch.testing.assert_close(op(x,offset,mask),actual,rtol=1e-5,atol=2e-6)
            with self.assertRaises(ValueError):
                op(x,offset,mask[:,:1])

    def test_border(self):
        x = torch.randn(1,3,7,9)
        grid = torch.randn(1,4,13,2)*3
        torch.testing.assert_close(sample_flow(x,grid,"border"),sample_flow(x,grid.clamp(-1,1)))

    def test_chunks(self):
        for n in (0,1,4,5,10,23):
            for core,context in ((1,0),(2,3),(8,2),(4,0)):
                output = []
                for window,keep in windows(range(n),core,context):
                    self.assertLessEqual(len(window),core+2*context)
                    output += window[keep]
                self.assertEqual(output,list(range(n)))
