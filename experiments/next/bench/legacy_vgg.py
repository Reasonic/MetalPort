"""Load only VGG and its pure Python dependencies from torchvision 0.14.1.

Isolated process only. The package imports ONNX registration code incompatible
with current torch. No VGG symbols are fabricated or rewritten.
"""
import sys
from types import ModuleType
from pathlib import Path


def load(root):
    for name in ('torchvision','torchvision.models'):
        directory = Path(root).resolve().joinpath(*name.split('.'))
        m = ModuleType(name)
        m.__path__=[str(directory)]
        m.__file__=str(directory/'__init__.py')
        sys.modules[name] = m
        if '.' in name:
            sys.modules['torchvision'].models=m
    from torchvision.models import vgg
    for symbol in vgg.__all__:
        setattr(sys.modules['torchvision.models'],symbol,getattr(vgg,symbol))
