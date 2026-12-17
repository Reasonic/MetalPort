"""Build a local wheel and a source-only review kit from an explicit file list."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import tomllib
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
VERSION = tomllib.loads((ROOT/"pyproject.toml").read_text())["project"]["version"]
DIST = ROOT/"dist"
NAME = f"metalport-{VERSION}"


def build(source_only=False):
    DIST.mkdir(exist_ok=True)
    (ROOT/".cache").mkdir(exist_ok=True)
    sources = [p for package in (ROOT/"metalport", ROOT/"metalport"/"compiler")
               for p in package.iterdir() if p.is_file() and p.suffix in {".py",".metal",".cu"}]
    extras = ["pyproject.toml","LICENSE","validate_compat.py","validate_real.py","real.lock.json",
              "REAL_MODELS.md","evidence/real-cpu/results.json","SPEED.md",
              "compare_real.py","evidence/kernel-checks.json","evidence/performance/gpu-accuracy.json",
              "evidence/performance/v012-mps.json","evidence/dynamic-mps/results.json",
              "evidence/tuned-mps/results.json","evidence/tuned-mps/sepconv.json",
              "evidence/tuned-mps/pwc.json","evidence/tuned-mps/liteflownet.json",
              "evidence/tuned-mps/unflow.json",
              "tests/test_speed.py","benchmark_placement.py","validate_metal_candidates.py",
              "evidence/placement/run-1.json","evidence/placement/run-2.json","evidence/placement/run-3.json",
              "tests/test_motion.py","examples/compat/network.py",
              "tests/test_factories.py","tests/test_kernel_adapters.py","tests/test_legacy_inputs.py",
              "tests/test_single_device.py","tests/test_storage.py",
              "examples/compat/inference.py","tests/test_compat.py","tests/test_framework.py",
              "evidence/compat-smoke.json","evidence/compat-ngpt.json"]
    sources.extend(ROOT/name for name in extras)
    with tempfile.TemporaryDirectory(dir=ROOT/".cache") as tmp:
        stage = Path(tmp)/NAME
        for src in sorted(sources):
            dst = stage/src.relative_to(ROOT)
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,dst)
        shutil.copyfile(ROOT/"COMPATIBILITY.md",stage/"README.md")
        # The compact source kit omits the research scripts and full report.
        tag = "v" + VERSION.removesuffix(".0") if VERSION.count(".") == 2 else "v" + VERSION
        url = f"https://github.com/Reasonic/MetalPort/blob/{tag}/"
        for doc in (stage/"README.md", stage/"SPEED.md"):
            text = doc.read_text()
            for link in ("PERFORMANCE.md", "experiments/next/round18/README.md"):
                text = text.replace(f"]({link}", f"]({url}{link}")
            doc.write_text(text)
        archive = DIST/(NAME+"-source.zip")
        with ZipFile(archive,"w",compression=ZIP_DEFLATED) as kit:
            for p in sorted(stage.rglob("*")):
                if p.is_file():
                    kit.write(p,p.relative_to(tmp))
        if not source_only:
            subprocess.run([sys.executable,"-m","pip","wheel","--disable-pip-version-check",
                            "--no-deps","--no-build-isolation","--no-index","-w",str(DIST),"."],
                           cwd=stage,check=True)
        else:
            with ZipFile(DIST/(NAME+"-py3-none-any.whl")) as built:
                for src in (stage/"metalport").rglob("*"):
                    if not src.is_file():
                        continue
                    assert built.read(str(src.relative_to(stage))) == src.read_bytes()
    wheel = DIST/(NAME+"-py3-none-any.whl")
    sums = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (archive,wheel)}
    (DIST/(NAME+"-sha256.json")).write_text(json.dumps(sums,indent=2)+"\n")
    print(sums)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-only", action="store_true")
    build(parser.parse_args().source_only)
