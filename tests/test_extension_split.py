import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from metalport.compiler.split_exports import load
from metalport.runtime import Unsupported
from metalport.placement import extension_device
import torch


class MixedExports(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "binding.cu"
        self.api = 'm.def("run_cuda", &run);'
        self.kernel = self.root / "kernel.cu"
        self.kernel.write_text("void run(int x) {}")

    def module(self, body, *others):
        self.manifest.write_text(
            "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { " + body + " }"
        )
        return load([self.manifest, self.kernel, *others], {})

    def test_duplicates(self):
        with self.assertRaises(Unsupported):
            self.module(self.api * 2)
        other = self.root / "other.cu"
        other.write_text(self.kernel.read_text())
        with self.assertRaises(Unsupported):
            self.module(self.api, other).run_cuda(5)

    def test_non_declarative(self):
        with self.assertRaises(Unsupported):
            self.module("initialize();" + self.api)

    def test_links(self):
        link = self.root / "alias.cu"
        link.symlink_to(self.kernel)
        with self.assertRaises(Unsupported):
            self.module(self.api, link)

    def test_real_device(self):
        self.assertEqual(
            extension_device(torch.device("mps"), "torch", "is_cuda"), "mps"
        )
