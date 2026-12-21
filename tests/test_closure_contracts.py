"""Regression checks for extension discovery and device command validation."""

import tempfile
from pathlib import Path
import unittest
import torch
from metalport.compiler.project import declaration
from metalport.runtime import Unsupported
from metalport import registered_geometry as geo

BUILD = """
from setuptools import setup
from subprocess import call, DEVNULL

def has_toolkit():
    try:
        call(["nvcc"], stdout=DEVNULL, stderr=DEVNULL)
        return True
    except FileNotFoundError:
        return False

def options():
    if torch.cuda.is_available():
        return []
    else:
        return ["-arch=compute_60"]

def build():
    mods = [CppExtension("other",sources=["cpu.cpp"])]
    if has_toolkit():
        from torch.utils.cpp_extension import CUDAExtension
        mods += [CUDAExtension("example._C",sources=["device.cu"],extra_compile_args=options())]
    return mods

def main():
    description = get_description()
    setup(ext_modules=build())

if __name__ == "__main__":
    main()
"""


class Contracts(unittest.TestCase):
    def test_static_factory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "setup.py"
            (path.parent / "device.cu").touch()
            path.write_text(BUILD)
            self.assertEqual(declaration(path, "example._C")["sources"], ["device.cu"])
            path.write_text(BUILD.replace("return []", "return arbitrary()"))
            with self.assertRaises(Unsupported):
                declaration(path, "example._C")

    def test_spline_bounds_and_mass(self):
        for d in range(1, 4):
            basis, ids = geo._basis(
                torch.tensor([[0.0, 1.0], [0.25, 0.5]]),
                torch.tensor([5, 5]),
                torch.tensor([0, 1], dtype=torch.uint8),
                d,
            )
            self.assertTrue((ids < 25).all())
            self.assertTrue((ids >= 0).all())
            torch.testing.assert_close(basis.sum(-1), torch.ones(2))
        with self.assertRaises(Unsupported):
            geo._basis(
                torch.ones(2, 1),
                torch.tensor([2]),
                torch.tensor([1], dtype=torch.uint8),
                3,
            )
        with self.assertRaises(Unsupported):
            geo._weight(
                torch.ones(2, 1),
                torch.ones(2, 1, 3),
                torch.ones(2, 1),
                torch.tensor([[0], [-1]]),
            )

    def test_radius_segments(self):
        x = torch.tensor([[0.0], [0.5], [0.75], [0.0]])
        p = torch.tensor([0, 0, 3, 4])
        t = geo._radius(x, x, p, p, 1.0, 1, 1, True)
        self.assertEqual(t.tolist(), [[0, 1, 2], [1, 0, 0]])
        with self.assertRaises(Unsupported):
            geo._radius(x, x, torch.tensor([0, 5, 4]), p, 1.0, 1, 1, True)

    def test_grid_extents(self):
        pos = torch.tensor([[0.0, 0.0], [2.0, 3.0], [1.0, 0.0]])
        self.assertEqual(geo._grid(pos, torch.ones(2), None, None).tolist(), [0, 11, 1])
        with self.assertRaises(Unsupported):
            geo._grid(pos, torch.zeros(2), None, None)
