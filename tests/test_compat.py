"""CPU-only integration and failure cases for the automatic inference paths."""
from contextlib import redirect_stderr
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
import metalport
from metalport.__main__ import main
from metalport.compat import prepare, run_script
from metalport.runtime import Unsupported


class DeviceRouting(unittest.TestCase):
    def test_default_target_fails_closed(self):
        from unittest.mock import patch
        with patch.object(torch.backends.mps, "is_available", return_value=False), \
                patch.dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0"):
            with self.assertRaisesRegex(RuntimeError, "MPS unavailable"):
                metalport.enable()
        with patch.dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1"):
            with self.assertRaisesRegex(RuntimeError, "FALLBACK=0"):
                metalport.enable()
        self.assertTrue(torch.is_grad_enabled())

    def test_placement_and_restoration(self):
        methods = torch.Tensor.cuda, torch.nn.Module.cuda, torch.cuda.is_available
        model = torch.nn.Linear(4,2).eval()
        with metalport.enable("cpu") as active:
            data = torch.ones(3,4,device="cuda:0")
            self.assertEqual(data.cuda(0,non_blocking=True).device.type,"cpu")
            self.assertEqual(data.cuda(torch.device("cuda")).device.type,"cpu")
            self.assertEqual(model.cuda()(data).shape,(3,2))
            self.assertIs(model.to("cuda"),model)
            self.assertEqual(data.to(0).device.type,"cpu")
            self.assertEqual(data.to(device="cuda",dtype=torch.float64).dtype,torch.float64)
            self.assertEqual(data.to(torch.float16).dtype,torch.float16)
            self.assertEqual(data.to(torch.ones(1,dtype=torch.int16)).dtype,torch.int16)
            self.assertEqual(torch.device(type="cuda", index=0).type,"cpu")
            self.assertEqual(torch.device("meta").type,"meta")
            self.assertEqual(torch.empty(1,device="meta").device.type,"meta")
            self.assertFalse(torch.is_grad_enabled())
            self.assertGreater(active.counts["tensor.cuda"],0)
            self.assertEqual(methods,(torch.Tensor.cuda,torch.nn.Module.cuda,torch.cuda.is_available))
        self.assertEqual(torch.device("cuda").type,"cuda")
        self.assertTrue(torch.is_grad_enabled())

    def test_no_device_collapse(self):
        x = torch.tensor(2)
        with metalport.enable("cpu"):
            for fn in (lambda:x.cuda(1), lambda:x.to("cuda:2"), lambda:torch.device("cuda",1),
                       lambda:torch.empty(2,device="cuda:1"), lambda:x.cuda("cpu")):
                with self.assertRaises(Unsupported):
                    fn()

    def test_manual_activation(self):
        metalport.enable("cpu")
        try:
            self.assertEqual(torch.ones(1).cuda().device.type, "cpu")
            with self.assertRaises(RuntimeError):
                metalport.enable("cpu")
        finally:
            metalport.disable()
        self.assertTrue(torch.is_grad_enabled())
        self.assertEqual(torch.device("cuda").type,"cuda")

    def test_rollback(self):
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaises(FileNotFoundError):
                metalport.enable("cpu",root=Path(path)/"missing")
        self.assertTrue(torch.is_grad_enabled())
        with self.assertRaises(ValueError):
            metalport.enable("cuda")
        self.assertEqual(torch.device("cuda").type, "cuda")


class ScriptRouting(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.entry = self.root/"infer.py"

    def test_prepare_without_imports(self):
        self.entry.write_text("from flash_attn import (\n flash_attn_func as attn,\n)\nraise Exception()\n")
        r = subprocess.run([sys.executable,"-B","-c",
            "import sys; from metalport.__main__ import main; main(); assert 'torch' not in sys.modules",
            "prepare",str(self.root),"--strict","--json"],check=True,capture_output=True,text=True)
        self.assertEqual(json.loads(r.stdout)["findings"][0]["kind"],"adapter")
        self.assertEqual(list(self.root.iterdir()),[self.entry])

    def test_manifest_and_unsupported(self):
        self.entry.write_text("from flash_attn import flash_attn_varlen_unknown\nimport missing_metalport_fixture\nobj.cuda(2)\n")
        (self.root/"requirements.txt").write_text("triton==3\n# tests\n")
        (self.root/"pyproject.toml").write_text('[project]\ndependencies = ["bitsandbytes"]')
        (self.root/"custom.cu").write_text("")
        (self.root/"broken.py").write_text("class invalid:")
        plan = prepare(self.root)
        self.assertEqual(plan["files_checked"],5)
        self.assertGreaterEqual(plan["review_count"],7)
        actions=str(plan["findings"])
        for word in ("triton","bitsandbytes","missing_metalport_fixture","device index","varlen","Native CUDA"):
            self.assertIn(word,actions)

    def test_aliased_adapter_members(self):
        self.entry.write_text("import flash_attn as fa\nf = fa.flash_attn_func\n")
        self.assertEqual(prepare(self.entry)["review_count"], 0)
        self.entry.write_text("import flash_attn as fa\nf = fa.flash_attn_varlen_unknown\n")
        plan = prepare(self.entry)
        self.assertEqual(plan["review_count"], 1)
        self.assertIn("flash_attn.flash_attn_varlen_unknown", str(plan["findings"]))

    def test_device_index_plan(self):
        self.entry.write_text("""import torch as t
t.device(type='cuda', index=1)
t.device('cuda', 2)
t.device('cpu', 1)
t.device('cuda', index=0)
""")
        self.assertEqual(prepare(self.entry)["review_count"], 2)

    def test_project_and_args(self):
        package = self.root/"mp_test_compat_package"
        package.mkdir()
        (package/"__init__.py").write_text("from .helper import attention\n")
        source = "from flash_attn.flash_attn_interface import (flash_attn_func as attention,)\n"
        (package/"helper.py").write_text(source)
        self.entry.write_text('''"""preserve docstrings"""
from __future__ import annotations
import sys, torch as t
from mp_test_compat_package import attention
from torch.cuda import synchronize as barrier
assert __name__ == "__main__" and __doc__ == "preserve docstrings"
assert sys.argv[1:] == ["--seed","108"]
where = "cuda" if t.cuda.is_available() else "cpu"
x = t.ones(1,3,1,4,device=where)
assert t.equal(attention(x,x,x),x)
barrier()
t.cuda.empty_cache()
class Custom:
    def cuda(self): return "unchanged"
assert Custom().cuda()=="unchanged"
''')
        original=self.entry.read_bytes()
        try:
            result=run_script(self.entry,["--seed","108"],"cpu")
            for key in ("flash_attn_func/sdpa","synchronize","empty_cache","device_choice"):
                self.assertEqual(result["calls"][key],1)
            self.assertEqual((package/"helper.py").read_text(), source)
            self.assertEqual(self.entry.read_bytes(), original)
            self.assertFalse((package/"__pycache__").exists())
        finally:
            for key in ("mp_test_compat_package","mp_test_compat_package.helper"):
                sys.modules.pop(key,None)

    def test_checkpoint(self):
        torch.save(torch.tensor([1,2]),self.root/"weights.pt")
        self.entry.write_text('''from pathlib import Path
from torch import load as read
path = Path(__file__).with_name("weights.pt")
for location in ("cuda:0", {"cpu":"cuda"}, None, lambda storage, tag:storage):
    assert read(path,map_location=location,weights_only=True).tolist()==[1,2]
''')
        self.assertEqual(run_script(self.entry,[],"cpu")["calls"]["load"],4)

    def test_cuda_tagged_checkpoint(self):
        from unittest.mock import patch
        # Tag real CPU storage as CUDA during save without using a GPU.
        with patch.object(torch.serialization, "location_tag",return_value="cuda:0"):
            torch.save(torch.tensor([8,9]),self.root/"weights.pt")
        self.entry.write_text("""from pathlib import Path
import torch
assert torch.load(Path(__file__).with_name("weights.pt"),weights_only=True).tolist()==[8,9]
""")
        self.assertEqual(run_script(self.entry,[],"cpu")["calls"]["load"],1)

    def test_successful_script_exit_records_report(self):
        self.entry.write_text("import torch\ntorch.ones(2).cuda()\nraise SystemExit(0)")
        report=self.root/"report.json"
        main(["run","--device","cpu","--report",str(report),str(self.entry)])
        self.assertEqual(json.loads(report.read_text())["calls"]["tensor.cuda"],1)

    def test_unsupported_adapter_and_cleanup(self):
        self.entry.write_text("""import torch, flash_attn as fa
x=torch.ones(1,2,1,4).cuda()
fa.flash_attn_func(x,x,x,dropout_p=0.5)
""")
        before=sys.argv,sys.path,sys.modules["__main__"],sys.meta_path[:]
        with self.assertRaises(Unsupported):
            run_script(self.entry,[],"cpu")
        self.assertEqual(before,(sys.argv,sys.path,sys.modules["__main__"],sys.meta_path))
        self.assertTrue(torch.is_grad_enabled())

    @unittest.skipUnless(find_spec("torchvision"), "Requires the vision extra")
    def test_mmcv(self):
        self.entry.write_text("""import torch
from mmcv.ops import modulated_deform_conv2d as dcn
x = torch.arange(9, dtype=torch.float32, device="cuda").reshape(1,1,3,3)
offset = torch.zeros(1,2,3,3).cuda()
mask = torch.full_like(x, 0.5)
y = dcn(x,offset,mask,torch.full((1,1,1,1), 3.0).cuda())
torch.testing.assert_close(y, 1.5*x)
""")
        report = run_script(self.entry, [], "cpu")
        self.assertEqual(report["calls"]["modulated_deform_conv2d/torchvision"], 1)

    def test_mamba(self):
        self.entry.write_text("""import torch
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as scan
u = torch.ones(1,6,3,device="cuda")
bc = torch.ones(1,2,2,3).cuda()
out=scan(u,u*0,torch.zeros(6,2),bc,bc,torch.ones(6),
         delta_bias=torch.zeros(6),delta_softplus=True)
ref=1+2*torch.log(torch.tensor(2.))*torch.arange(1,4)
torch.testing.assert_close(out,ref.expand_as(out))
""")
        self.assertEqual(run_script(self.entry,[],"cpu")["calls"]["selective_scan_fn/serial"],1)

    def test_error_status_and_no_overwrite(self):
        self.entry.write_text("raise SystemExit(17)")
        with self.assertRaises(SystemExit) as exit:
            main(["run","--device","cpu",str(self.entry)])
        self.assertEqual(exit.exception.code,17)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit:
            main(["run","--device","cpu","--report",str(self.entry),str(self.entry)])
        self.assertEqual(exit.exception.code,2)
        self.assertEqual(self.entry.read_text(),"raise SystemExit(17)")
