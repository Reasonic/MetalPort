"""The Core ML models of t_muse_ane give the right sums. Runs on the CPU only: neither the GPU nor the Neural Engine is used."""
import platform
import re

import pytest

from validation.gguf import t_muse_ane as ane

pytestmark = pytest.mark.skipif(platform.system() != "Darwin" or int(platform.mac_ver()[0].split(".")[0]) < 15, reason="needs macOS 15")


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    patch = pytest.MonkeyPatch()
    patch.setenv("MP_CPU", "1")
    done = ane.main(tmp_path_factory.mktemp("ane"), "tiny")
    patch.undo()
    return done.stdout + done.stderr


@pytest.mark.parametrize("arm", ane.ARMS)
def test_sums(results, arm):
    part = re.search(rf"^{arm}: .*\n((?:  .*\n)*)", results, re.M)
    assert part, results
    if "needs macOS 26" in part[0]:
        pytest.skip("8-bit inputs need macOS 26")
    assert "=NE" not in part[1]
    assert "in our own surface" in part[1], part[0]
    limit = 6e-3 if arm in ("half4", "half8", "given", "block4", "scaled4", "given8h", "given8hL", "pieces4h") else 6e-2 if arm == "ffn4" else 3e-2
    assert float(re.search(r"sums: (\S+) rms", part[1])[1]) < limit, part[0]


def test_unknown_names(tmp_path):
    with pytest.raises(SystemExit):
        ane.main(tmp_path, "tiny", "byte5")
    with pytest.raises(SystemExit):
        ane.main(tmp_path, "speed")
