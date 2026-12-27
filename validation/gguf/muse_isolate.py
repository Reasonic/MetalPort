"""Separate runtime changes from shader changes before timing a new architecture."""
from argparse import Namespace
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from metalport.gguf import backend, build_moe
from metalport.gguf.engine import LIBS, WORKER
from . import build_command_submission as submit
from . import muse_direct as direct

METAL = "libggml-metal.1.dylib"
RUNTIME = "libllama.1.dylib"
NAME = "museSubmit48"


def patch_sources(raw, mode):
    direct.require(mode == NAME, "Unknown scheduling experiment")
    updated = submit.apply(raw.copy(), "earlycommit")
    direct.require({k for k in raw if updated[k] != raw[k]} == {submit.CONTEXT},
                   "Expected only an encoder boundary change")
    return updated


def manifest(lib):
    return {k: backend.sha(lib/k) for k in (*LIBS, WORKER)}


def clone(stock, worker, dst):
    backend.check_binary(stock, stock=True)
    shutil.copytree(stock, dst, symlinks=True)
    direct.require(not (dst/WORKER).exists() and not (dst/WORKER).is_symlink(), "Unexpected worker")
    shutil.copy2(worker, dst/WORKER)
    backend.check_binary(dst, stock=True)


def replace_library(dst, source, name):
    target = (dst/name).resolve(strict=True)
    direct.require(target.parent == dst.resolve(), "External library reference")
    shutil.copy2(source/name, target)


def stage(root, save, read, check):
    check(600)
    stock = root / "control/stock"
    worker = root / "build-np2earlycommit/packed" / WORKER
    direct.require(backend.sha(worker) == read("pairs-np2earlycommit")[0]["candidate"]["manifest"][WORKER],
                   "Unverified worker")
    out = root / ("build-" + NAME)
    if not out.exists():
        with TemporaryDirectory(dir=root) as tmp:
            tmp = Path(tmp)
            args = Namespace(source=root/"src", release=stock, out=tmp/"compile")
            build_moe.build(args, [NAME], submit.HASHES, patch_sources)
            dst = tmp / "pending/packed"
            clone(stock, worker, dst)
            replace_library(dst, args.out/NAME, METAL)
            backend.check_binary(dst, stock=False)
            direct.require(all(backend.sha(dst/k) == backend.sha(stock/k) for k in LIBS if k != METAL),
                           "Non-Metal library changed")
            dst.parent.rename(out)
    sig = manifest(out/"packed")
    if read("muse-layout-"+NAME):
        direct.require(read("muse-layout-"+NAME)["manifest"]==sig, "Schedule build changed")
    save("muse-layout-"+NAME, dict(manifest=sig, mode="earlycommit",
                                  source_sha256=submit.HASHES[submit.CONTEXT]))


def localize(root, key, save, read, check, log):
    model = root/"models"/direct.MODEL
    direct.require(backend.sha(model)==direct.SHA, "Checkpoint mismatch")
    original = read("glimmer15-code-rejected")
    ids, ref = direct.prepare(root, model, check)
    lab = root / "build-np2earlycommit/packed"
    stock = root / "control/stock"
    direct.require(direct.digest(ids["code"]) == original["meta"]["input_sha256"],
                   "Code fixture changed")
    record = {}
    for name, changes in (("stock",()), ("lab",(METAL,RUNTIME)), ("runtime",(RUNTIME,)),
                          ("metal",(METAL,)), ("schedule",())):
        check(450)
        with TemporaryDirectory(dir=root) as tmp:
            dst = Path(tmp)/"trial"
            clone(stock, lab/WORKER, dst)
            for lib in changes:
                replace_library(dst,lab,lib)
            if name == "schedule":
                replace_library(dst,root/("build-"+NAME)/"packed",METAL)
            sig = manifest(dst)
            for k,value in sig.items():
                expected = original["meta"]["builds"]["lab" if k in changes else "stock"][k]
                if name == "schedule" and k == METAL:
                    expected=read("muse-layout-"+NAME)["manifest"][k]
                direct.require(value == expected, "Wrong isolation library")
            log(key,"diagnostic",name)
            try:
                row=direct.invoke(dst,model,ids["code"],probe_first=True)
            except (RuntimeError,ValueError) as exc:
                if name not in ("runtime","metal"):
                    raise
                record[name]=dict(error=str(exc)[:180])
                save(key+"-isolation", record)
                continue
            if name in ("stock","lab"):
                direct.require(all(original["pair"][name][k]==row[k] for k in direct.DIGESTS),
                               "Repeated run changed "+name)
            record[name]=dict(manifest=sig, row=row)
            save(key+"-isolation",record)
    direct.require(record["stock"]["row"]["first32_sha256"]==ref["tokens_sha256"],
                   "Official stock prefix changed")
    direct.require(all(record["stock"]["row"][k]==record["schedule"]["row"][k]
                       for k in (*direct.DIGESTS, "first_score_sha256")),
                   "Scheduling-only build missed exactness")


def benchmark(root,key,save,read,check,log):
    stage(root,save,read,check)
    localize(root,key,save,read,check,log)
    direct.benchmark(root,key,save,read,check,log,schedule_only=True)
