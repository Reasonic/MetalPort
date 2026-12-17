from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension

setup(
    name="stateful",
    ext_modules=[CUDAExtension("stateful_cuda", ["bindings.cpp", "operators.cu"])],
)
