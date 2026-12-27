"""Single guarded comparison for the local PM. No GPU work on import."""

import os
import shutil
import sys
import tempfile
from argparse import Namespace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from metalport.gguf import backend, build_moe
from metalport.gguf.engine import WORKER, LIBS
from . import compare_verifiers, engine_ceiling, engine_fixture, engine_diverse
from .compare_joint import METAL, check_pair
from .discovery import decide
from .improvement_gate import assess
from .improvement_loop import HOME, GUARD, ROOT, PREVIOUS, load, save, validate_name

CACHE = ROOT / ".cache"
ENGINE = CACHE / "engine-v1"
SOURCE = CACHE / "qwen4-bench/iq4-60/llama.cpp-b13044"
MODEL = CACHE / "qwen4-bench/trace10/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
OPTIONS = dict(
    predictor="mtp", plugin="qwen4-mtp", depth=3, draft_rows=65536, replay=True
)


def manifest(folder):
    lib = folder / "packed"
    hashes = load(lib / (WORKER + ".json"))
    if hashes != {k: backend.sha(lib / k) for k in (*LIBS, WORKER)}:
        raise ValueError("Artifact manifest mismatch")
    return hashes


def old_pairs(mode, base):
    pairs = []
    for i in range(5):
        for n in (16, 32):
            files = {
                s: PREVIOUS / f"pair-{mode}-{base}-{n}-{i}-{s}.json"
                for s in ("direct", "candidate")
            }
            if all(p.exists() for p in files.values()):
                order = sorted(files, key=lambda s: files[s].stat().st_mtime_ns)
                pairs.append(
                    dict(round=i, order=order, **{s: load(p) for s, p in files.items()})
                )
    return pairs


def previous():
    # Keep prior rejections and exploratory work visible without treating
    # changes to the prediction policy as fixed-work experiments.
    archive = {}
    for path in sorted(PREVIOUS.glob("pair-*-candidate.json")):
        _, mode, base, *_ = path.name.split("-")
        key = f"{mode} vs {base}"
        if key in archive:
            continue
        pairs = old_pairs(mode, base)
        archive[key] = dict(
            candidate=mode, control=base, pairs=len(pairs), **assess(pairs)
        )
    return archive


def build(folder, control, job):
    dest = folder / "candidate"
    if dest.exists():
        return dest
    if not job.get("builder"):
        return ENGINE / ("round5-" + validate_name(job["candidate"]))
    name = validate_name(job["builder"])
    if not name.startswith("build_"):
        raise ValueError(name)
    source = folder / "builder.py"
    if (
        source.resolve().parent != folder.resolve()
        or backend.sha(source) != job["builder_sha256"]
    ):
        raise ValueError("Builder changed after PM assignment")
    spec = spec_from_file_location("validation.gguf." + name, source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    mode = validate_name(job["candidate"])
    if mode not in module.MODES:
        raise ValueError("Unknown build variant")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        out = work / "builds"
        build_moe.build(
            Namespace(source=SOURCE, release=control / "packed", out=out),
            [mode],
            module.HASHES,
            module.patch_sources,
        )
        staged = work / "worker"
        shutil.copytree(control, staged, symlinks=True)
        lib = staged / "packed"
        target = lib / build_moe.LIBRARY
        if target.is_symlink():
            raise ValueError("Library must be local")
        shutil.copy2(out / mode / build_moe.LIBRARY, target)
        hashes = manifest(control)
        hashes[METAL] = backend.sha(lib / METAL)
        save(lib / (WORKER + ".json"), hashes)
        manifest(staged)
        staged.rename(dest)
    return dest


def run(folder, job):
    result = folder / "result.json"
    if result.exists():
        return load(result)
    control = ENGINE / ("round5-" + validate_name(job["control"]))
    manifest(control)
    test = build(folder, control, job)
    compare_verifiers.libraries(control, test)
    configs = {
        "direct": (control, job["control"]),
        "candidate": (test, job["candidate"]),
    }
    hashes = {side: manifest(path) for side, (path, _) in configs.items()}
    pairs_path = folder / "pairs.json"
    pairs = load(pairs_path) if pairs_path.exists() else []
    for pair in pairs:
        for s, expected in hashes.items():
            if pair[s]["manifest"] != expected:
                raise ValueError("Checkpoint build changed")
    gold = load(ROOT / "evidence/qwen4/verification-logits.json")
    if backend.model_hashes(MODEL) != gold["model_sha256"]:
        raise ValueError("Fixture model changed")
    if job["area"] == "profile":
        from .profile_components import profile

        for n in (16, 32):
            path = folder / f"profile{n}.json"
            if not path.exists():
                trace = profile(MODEL, test, GUARD / f"direct{n}", gold, **OPTIONS)
                check_pair(load(PREVIOUS / f"fresh{n}.json"), trace["audit"])
                save(path, trace)
        return dict(decision="profiled", reason="New diagnostic traces for 16K and 32K")
    if job.get("discovery"):
        screen = folder / "screen.json"
        samples = load(screen) if screen.exists() else []
        for pair in samples:
            if any(pair[s]["manifest"] != value for s, value in hashes.items()):
                raise ValueError("Screen build changed")
        for i in range(2):
            measure_round(i, configs, hashes, gold, screen, samples)
            rounds = [p for p in samples if p["round"] <= i]
            audit = assess(rounds)
            if audit["decision"] != "incomplete":
                raise ValueError(audit["reason"])
            savings = [
                [
                    100 * (1 - p["candidate"]["stats"]["wall_ms"] / p["direct"]["stats"]["wall_ms"])
                    for p in rounds if p["direct"]["stats"]["prompt_n"] == length
                ] for length in (16384, 32768)
            ]
            action = decide(*savings)
            if action == "defer":
                return dict(audit, decision="deferred", reason="Weak discovery screen. No qualification.")
            if action == "full":
                break
        else:
            raise ValueError("No discovery decision")
    for i in range(5):
        measure_round(i, configs, hashes, gold, pairs_path, pairs)
    report = assess(pairs)
    if report["decision"] != "incomplete":
        return report
    return transfer_check(folder, control, test, hashes, pairs)


def measure_round(i, configs, hashes, gold, pairs_path, pairs):
    for n in (16, 32) if i % 2 == 0 else (32, 16):
        if any(
            x["round"] == i and x["direct"]["stats"]["prompt_n"] == n * 1024
            for x in pairs
        ):
            continue
        order = ["direct", "candidate"]
        if (i % 2 == 1) ^ (n == 32):
            order.reverse()
        pair = dict(round=i, order=order)
        for side in order:
            path, mode = configs[side]
            print("Run", n, i, side, mode, flush=True)
            row = engine_fixture.measure(
                MODEL, path, GUARD / f"direct{n}", gold, **OPTIONS
            )
            pair[side] = dict(row, manifest=hashes[side], mode=mode)
        check_pair(pair["direct"], pair["candidate"])
        pairs.append(pair)
        save(pairs_path, pairs)


def transfer_check(folder, control, test, hashes, pairs):
    transfer = []
    for name in ("smol", "q25", "q35"):
        small = CACHE / "independent" / (name + ".gguf")
        path = folder / (name + ".json")
        if not path.exists():
            record = compare_verifiers.measure(small, control, test, repeats=5)
            record["diverse"] = engine_diverse.measure(small, test)
            save(path, record)
        transfer.append(load(path))
    path = folder / "rollback.json"
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            exe = Path(tmp) / "probe"
            engine_ceiling.compile_diagnostic(SOURCE, test, exe)
            ids = list(map(int, (GUARD / "direct16/ids.txt").read_text().split()))[
                2:1026
            ]
            probe = engine_ceiling.probe(exe, MODEL, ids, 64, 4096)
            save(path, dict(probe, manifest=hashes["candidate"]))
    return assess(pairs, transfer, load(path))


def main():
    if len(sys.argv) != 2 or "MP_LOOP_GUARD_FD" not in os.environ:
        raise SystemExit("Use improvement_loop run")
    fd = int(os.environ["MP_LOOP_GUARD_FD"])
    if not os.path.samestat(os.fstat(fd), (GUARD / "guard.lock").stat()):
        raise SystemExit("Missing shared GPU lock")
    folder = HOME / "runs" / validate_name(sys.argv[1])
    job = load(folder / "job.json")
    report = run(folder, job)
    save(folder / "result.json", report)
    print(report)


if __name__ == "__main__":
    main()
