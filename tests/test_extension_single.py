"""Single-unit bindings, scoped constructors and device checks."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from metalport.compiler.project import declaration
from metalport.compiler.extension import unit
from metalport.runtime import Unsupported


class SingleUnit(unittest.TestCase):
    def test_qualified(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "setup.py"
            setup = """from setuptools import setup
from torch.utils import cpp_extension
raise RuntimeError()
setup(ext_modules=[cpp_extension.CUDAExtension('one',['one.cu'])])
"""
            file.write_text(setup)
            self.assertEqual(declaration(file, "one")["sources"], ["one.cu"])
            for text in (
                setup.replace("torch.utils", "somewhere"),
                setup.replace("cpp_extension.CUDA", "other.CUDA"),
                setup.replace("cpp_extension.CUDA", "CUDA"),
            ):
                file.write_text(text)
                self.assertIsNone(declaration(file, "one"))

    def test_decimal_directive(self):
        self.assertIn("20.", unit("#define BOUND 20."))
        with self.assertRaises(Unsupported):
            unit('#define BOUND 20. #include "elsewhere"')
