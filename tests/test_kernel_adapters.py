"""Contracts for filtered activations, recurrent kernels and optional device guards."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch.nn import functional as F

from metalport import aliasfree, ssm
from metalport.compat import run_script, transform
from metalport.extensions import filtered_activation_loader
from metalport.runtime import Unsupported, session
from metalport.scan import selective_scan_fn, mamba_inner_fn


def targets():
    return ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]


class FilteredActivation(unittest.TestCase):
    def test_replicated_edges_and_phase(self):
        gen = torch.Generator().manual_seed(108)
        def rand(*args):
            return torch.randn(*args, generator=gen)
        for length in (1, 2, 7, 32, 257):
            x = rand(2, 3, length + 2)[..., 1:-1]
            up = rand(1, 1, 12) * .1
            down = rand(1, 1, 12) * .1
            a, b = rand(3) * .25, rand(3) * .25
            expected = aliasfree._reference(x, up, down, a, b)
            for target in targets():
                with self.subTest(target=target, n=length), session(target) as counts:
                    out = aliasfree.load().forward(*(t.to(target) for t in (x, up, down, a, b)))
                    torch.testing.assert_close(out.cpu(), expected, rtol=1e-5, atol=2e-6)
                    self.assertEqual(sum(counts.values()), 1)

    def test_invalid_filter_and_unknown_build(self):
        with session("cpu"), self.assertRaises(Unsupported):
            aliasfree.forward(torch.zeros(2,3,4), torch.ones(1,1,8), torch.ones(1,1,8),
                              torch.ones(3), torch.ones(3))
        self.assertFalse(filtered_activation_loader(Path("load.py"), "cpp_extension.load('other')"))


class Recurrence(unittest.TestCase):
    def test_add_norm(self):
        torch.manual_seed(64)
        x = torch.randn(2, 5, 11).half()
        residual = torch.randn(x.shape)
        weight, bias = torch.randn(11).half(), torch.randn(11).half()
        s = x.float() + residual
        for target in targets():
            with session(target):
                args = [v.to(target) for v in (x, weight, bias, residual)]
                y, state = ssm.rms_norm_fn(*args, prenorm=True)
                ref = F.rms_norm(s, (11,), weight.float(), 1e-6) + bias.float()
                torch.testing.assert_close(state.cpu(), s)
                torch.testing.assert_close(y.cpu(), ref.half(), atol=.002, rtol=.002)
                y = ssm.layer_norm_fn(*args)
                ref = F.layer_norm(s, (11,), weight.float(), bias.float(), 1e-6)
                torch.testing.assert_close(y.cpu(), ref.half(), atol=.002, rtol=.002)
                self.assertEqual(ssm.rms_norm_fn(*args[:3], prenorm=True,
                                                residual_in_fp32=True)[1].dtype, torch.float32)

    def test_scan_gate_and_state_update(self):
        torch.manual_seed(9)
        batch, width, length, states = 2, 7, 5, 3
        x, dt, z = torch.randn(3, batch, width, length)
        a = -torch.rand(width, states)
        b, c = torch.randn(2, batch, states, length)
        d, bias = torch.randn(2, width)
        state = torch.zeros(batch, width, states)
        expected = []
        for i in range(length):
            step = F.softplus(dt[...,i]+bias)[..., None]
            state = torch.exp(step*a)*state + step*b[:,None,:,i]*x[...,i,None]
            expected.append(((state*c[:,None,:,i]).sum(-1) + d*x[...,i])*F.silu(z[...,i]))
        expected = torch.stack(expected, -1)
        for target in targets():
            with session(target) as count:
                u, delta, A, B, C, D, gate, skip = [t.to(target) for t in (x,dt,a,b,c,d,z,bias)]
                y, last = selective_scan_fn(u,delta,A,B,C,D,gate,skip,True,True)
                torch.testing.assert_close(y.cpu(), expected, rtol=3e-5, atol=1e-5)
                torch.testing.assert_close(last.cpu(), state, rtol=3e-5, atol=1e-5)
                live = torch.zeros_like(last)
                outputs = []
                for i in range(length):
                    outputs.append(ssm.selective_state_update(live,u[...,i],delta[...,i],A,
                                   B[...,i],C[...,i],D,gate[...,i],skip,True))
                torch.testing.assert_close(torch.stack(outputs,-1).cpu(), expected, rtol=3e-5, atol=1e-5)
                torch.testing.assert_close(live.cpu(), state, rtol=3e-5, atol=1e-5)
                self.assertEqual(sum(count.values()), 1+length)

    def test_inner_projection(self):
        torch.manual_seed(32)
        args = [torch.randn(*shape)*.2 for shape in [(2,8,5),(4,1,3),(4,),(5,4),(4,1),(6,4),(6,)]]
        a,d,bias = -torch.rand(4,2),torch.rand(4),torch.rand(4)
        x,z=args[0].chunk(2,1)
        u=F.silu(F.conv1d(F.pad(x,(2,0)),args[1],args[2],groups=4))
        dt,b,c=F.linear(u.transpose(1,2),args[3]).split((1,2,2),-1)
        with session("cpu"):
            seq=selective_scan_fn(u,F.linear(dt,args[4]).transpose(1,2),a,b.transpose(1,2),c.transpose(1,2),
                                  d,z,bias,True)
            ref=F.linear(seq.transpose(1,2),args[5],args[6])
        for target in targets():
            with session(target):
                out=mamba_inner_fn(*(v.to(target) for v in args),a.to(target),D=d.to(target),delta_bias=bias.to(target))
                torch.testing.assert_close(out.cpu(),ref,atol=1e-5,rtol=1e-5)

    def test_reject_nonmatching_contracts(self):
        with session("cpu"):
            x=torch.ones(1,4)
            with self.assertRaises(Unsupported):
                ssm.selective_state_update(torch.ones(1,4,3),x,x,x,x,x)
            with self.assertRaises(Unsupported):
                ssm.rms_norm_fn(x,x,None)
            with self.assertRaises(Unsupported):
                ssm.rms_norm_fn(x.double(),x[0],None)

    def test_portable_guards_and_imports(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"probe.py"
            p.write_text("""import torch
from mamba_ssm.ops.triton.layernorm import RMSNorm
from mamba_ssm.ops.triton.selective_state_update import selective_state_update
if torch.cuda.is_available():
    torch.cuda.manual_seed(9)
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
if torch.cuda.is_available():
    raise RuntimeError('capability checks must retain native behavior')
layer = RMSNorm(8, device=device)
assert layer(torch.ones(2,8,device=device)).device.type == device.type
assert selective_state_update.__module__ == 'metalport.ssm'
""")
            for mode in ("source","dynamic"):
                for target in targets():
                    report=run_script(p,[],device=target,placement=mode)
                    self.assertEqual(report["calls"]["device_choice"],1)
                    self.assertEqual(report["calls"]["rms_norm/torch"],1)
            p.write_text("""import torch
def decode(cg=False):
    if cg:
        update_graph_cache()
    return torch.cuda.CUDAGraph()
""")
            _, events=transform(p)
            self.assertFalse(any(e["kind"]=="adapter" for e in events))
