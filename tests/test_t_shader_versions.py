"""Which shaders t_shader_versions reads, and what older macOS gets. The Metal compiler runs on the CPU, no GPU work."""
import os
from pathlib import Path
import platform

import pytest

from validation.gguf import t_shader_versions as versions

BACKEND = os.environ.get("MP_TEST_BACKEND")


def test_every_older_macos_is_covered():
    assert versions.VERSIONS == {"3.0": "macOS 13", "3.1": "macOS 14", "3.2": "macOS 15"}


@pytest.mark.skipif(not BACKEND or platform.system() != "Darwin", reason="needs a built backend")
@pytest.mark.parametrize("mode", ("packed", "fast"))
def test_the_shaders_compile_for_older_macos(mode):
    for files in versions.check([Path(BACKEND) / mode / "libggml-metal.1.2.0.dylib"]).values():
        assert len(files) > 30 and all(isinstance(x, int) for x in files.values()), files
