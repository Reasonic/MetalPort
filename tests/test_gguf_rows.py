"""A worker that drafted once must not stay slower: direct requests give the rollback rows of recurrent models back."""
import json
import subprocess

import pytest

from test_gguf_dflash2 import ROOT, build_worker, needs_libs

MODEL = ROOT / ".cache/independent/q35.gguf"
IDS = [(i*i + 7*i) % 5000 + 100 for i in range(60)]


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    folder = tmp_path_factory.mktemp("rows")
    build_worker(folder)
    return folder / "metalport-engine"


class Rows:
    def __init__(self, binary):
        self.p = subprocess.Popen([binary, MODEL, "2048", "3", "none"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert json.loads(self.p.stdout.readline())["hybrid"]

    def __call__(self, mode, count=24, **request):
        self.p.stdin.write(json.dumps(dict(ids=IDS, max_tokens=count, predictor=mode, stop_eos=False, audit=True, **request)).encode() + b"\n")
        self.p.stdin.flush()
        got = json.loads(self.p.stdout.readline())
        return (got["tokens"], got["scores_sha256"]), got["stats"]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.p.stdin.close()
        self.p.wait(20)


@needs_libs
@pytest.mark.skipif(not MODEL.exists(), reason="small recurrent model missing")
def test_direct_requests_give_the_rollback_rows_back(binary):
    with Rows(binary) as fresh:
        want, stats = fresh("direct")
        assert stats["rollback_rows"] == 0
    with Rows(binary) as w:
        for mode, rows in (("direct", 0), ("lookup", 3), ("lookup", 3), ("direct", 0), ("direct", 0), ("lookup", 3), ("direct", 0)):
            got, stats = w(mode, release_n=1)
            assert got == want and stats["rollback_rows"] == rows


@needs_libs
@pytest.mark.skipif(not MODEL.exists(), reason="small recurrent model missing")
def test_short_requests_and_saved_prompts_keep_the_rows(binary):
    with Rows(binary) as w:
        want, _ = w("direct")
        w("lookup")
        assert w("direct", release_n=25)[1]["rollback_rows"] == 3       # too short to pay for a new context
        first, _ = w("lookup", cache_mb=64)
        got, stats = w("direct", release_n=1, cache_mb=64)              # a new context would drop the saved prompt
        assert stats["rollback_rows"] == 3 and stats["cache_n"] > 0 and got == first == want
        got, stats = w("direct", release_n=1)                           # without the option nothing is kept
        assert stats["rollback_rows"] == 0 and got == want
