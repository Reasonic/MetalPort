"""Exercise the built wheel with the bundled sources outside this checkout, offline."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from package_compat import DIST, NAME, ROOT


def verify():
    sums = json.loads((DIST / (NAME + "-sha256.json")).read_text())
    wheel = DIST / (NAME + "-py3-none-any.whl")
    source = DIST / (NAME + "-source.zip")
    for path in (wheel, source):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sums[path.name]
        with ZipFile(path) as archive:
            assert archive.testzip() is None
            prefix = "" if path == wheel else NAME + "/"
            for src in (ROOT / "metalport" / "compiler").glob("*.py"):
                key = prefix + src.relative_to(ROOT).as_posix()
                assert archive.read(key) == src.read_bytes(), key
            for item in archive.namelist():
                assert not Path(item).is_absolute() and ".." not in Path(item).parts
                assert "__pycache__" not in item and ".cache/" not in item
                assert b"/Users/" not in archive.read(item), item
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        assert not base.is_relative_to(ROOT)
        target = base / "installed"
        kit = base / "src" / NAME
        with ZipFile(source) as archive:
            archive.extractall(base / "src")
        env = dict(os.environ, PYTHONPATH=str(target), PYTHONDONTWRITEBYTECODE="1")
        def invoke(*args):
            r = subprocess.run(args, cwd=base, env=env, text=True, capture_output=True)
            if r.returncode:
                print(r.stdout[-1500:],r.stderr[-1800:],file=sys.stderr)
                r.check_returncode()
            return r
        invoke(sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
               "--no-index", "--no-deps", "--target", target, wheel)
        check = invoke(sys.executable, "-c", "import metalport,torch;print(metalport.__file__);print(torch.__version__)")
        location, torch_version = check.stdout.strip().splitlines()
        assert Path(location).is_relative_to(target)
        cli = target / "bin" / "metalport"
        example = kit / "examples" / "compat"
        plan = json.loads(invoke(cli,"prepare",example,"--strict","--json").stdout)
        assert plan["review_count"] == 0
        report = base / "run.json"
        result = invoke(cli,"run","--device","cpu","--report",report,example/"inference.py","--tokens","19")
        assert json.loads(report.read_text()) == json.loads((kit/"evidence"/"compat-smoke.json").read_text())
        fast_report = base / "source.json"
        fast = invoke(cli,"run","--device","cpu","--placement","source","--report",fast_report,
                      example/"inference.py","--tokens","19")
        assert fast.stdout == result.stdout
        assert json.loads(fast_report.read_text()) == dict(json.loads(report.read_text()),placement="source")
        suite = invoke(sys.executable, "-m", "unittest", "discover", "-s", kit/"tests")
        count = int(re.search(r"Ran (\d+) tests", suite.stderr)[1])
        assert count >= 44 and suite.stderr.strip().endswith("OK"), suite.stderr[-650:]
        output = dict(sha256=sums, python=sys.version.split()[0], torch=torch_version,
                      device="cpu", tests_passed=count, installed_outside_checkout=True,
                      prepare_review_items=plan["review_count"], report_matches=True,
                      example=result.stdout.strip())
        (ROOT/"evidence"/(NAME+"-wheel.json")).write_text(json.dumps(output,indent=2)+"\n")
        print(output)


if __name__ == "__main__":
    verify()
