"""Exact and fast execution modes of one installed backend.

exact: the default. The library in <backend>/<variant> must reproduce the reference scores.
fast:  the library in <backend>/fast. Its arithmetic is rounded, so scores and sometimes text differ.
       A label next to it names the architectures whose quality was tested.
The label binds the library by hash, and exact mode refuses any labelled library.
auto:  fast where its loss of quality was measured on this chip with this model and is small, else exact.
"""

import json
import os
from pathlib import Path
import shutil
import struct
import tempfile

from . import backend as gguf

MODES = ("exact", "fast")
AUTO = "auto"
# Where fast mode keeps chats by itself: architecture, and the chips where its kept chats passed every test. None: every chip.
KEPT_CHATS = {"qwen4exp": None, "muse-glimmer": ("M4 Max",)}

# Where fast mode is faster and its loss of quality was measured: chip, architecture, general.file_type (14 Q4_K, 30 IQ4_XS).
# Limits: perplexity plus 2 standard errors less than 1% above llama.cpp. On an M2 fast mode gains nothing, other chips were not tested.
TESTED = {
    "M4 Max": {"muse-glimmer": 14, "qwen4exp": 30},
    "M5": {"muse-glimmer": 14, "qwen4exp": 30},
    "M5 Max": {"qwen4exp": 30},
}
# Where exact mode gives the same score digests when a prompt is read in two parts, the first being the chat template's own beginning.
# Shown with Muse Glimmer for 170, 190, 1,115 and 3,929 tokens (validation/gguf/t_shared_prompt.py).
SPLIT_EQUAL = {"M4 Max": {"muse-glimmer": 14}, "M5": {"muse-glimmer": 14}}
FAST = "fast"
LABEL = "metalport-mode.json"
# Which engine answers in fast mode: MetalPort's own one, in <backend>/own, or the one on llama.cpp, in <backend>/fast. Exact mode is llama.cpp's.
METALPORT, LLAMA = "metalport", "llama.cpp"
ENGINES = (AUTO, METALPORT, LLAMA)
# Where auto takes our own: chip, architecture, general.file_type, on or off. Each line goes by itself and is turned on once its checks have passed, see docs/NATIVE_ENGINE.md.
# If anything wrong is found later, turning its line off gives that Mac and model back to llama.cpp's engine.
OWN_LINES = (
    ("M4 Max", "muse-glimmer", 14, False),
    ("M5", "muse-glimmer", 14, False),
    ("M4 Max", "qwen4exp", 30, False),
)
# What one chat may need at most in our own engine, so that it is never refused: KiB a token in the layers that see the whole text, MiB for the windows of the others (the text's end and three places
# before it where the chat can go on, each 9 blocks of 256 tokens), KiB a token in all layers, and the engine's usual limit for all chats in MiB (Qwen4: the 700 MB of chats-mb.txt). From the sizes of its blocks (core/muse.h, core/qwen4.h
# and the drafts'), with a small margin. tests/test_own_chats_room.py checks it with the engine's own store
OWN_CHATS = {"muse-glimmer": (13, 576, 72, 1024), "qwen4exp": (24, 96, 29, 667)}
# The Core ML models that our own engine takes for long prompts of Qwen4, by core/qwen4/neural.mm. Three of these names are also those of other models, which llama.cpp's engine takes
OWN_MODELS = tuple(f"read{n}-2048x12288.mlmodelc" for n in (512, 640, 768, 1024, 1280, 1536, 2048))
OWN_MACOS = 26          # the oldest one it was tested on
OWN = "own"
OWN_LABEL = "metalport-own.json"
BOUND = ("libggml-metal.1.dylib", "libllama.1.dylib", "metalport-engine")
# Fixed-size GGUF value types: 0-7 integers, FP32 and bool, 10-12 64-bit.
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def keeps_chats(model, chip):
    """Whether fast mode keeps chats unless told otherwise: only where kept chats of this model passed every test."""
    arch = architecture(model)
    return arch in KEPT_CHATS and (KEPT_CHATS[arch] is None or chip in KEPT_CHATS[arch])


def room_for_a_chat(model, context):
    """MiB that one chat of our own engine may need at this context, and the limit that the engine takes by itself. (0, 0): a model without a number."""
    far, windows, near, usual = OWN_CHATS.get(architecture(model), (0, 0, 0, 0))
    return (min(far*context//1024 + windows, near*context//1024 + 64) if near else 0), usual


def architecture(model):
    """Read general.architecture without loading the model."""
    return header(model, ("general.architecture",))["general.architecture"]


def header(model, names):
    """Read some text and integer values of a model's header without loading it. Without an architecture it is an error."""
    found = {}
    with Path(model).open("rb") as f:

        def take(n):
            data = f.read(n)
            if len(data) != n:
                raise ValueError("Invalid GGUF")
            return data

        def number(kind="<Q"):
            return struct.unpack(kind, take(struct.calcsize(kind)))[0]

        def text(limit=1 << 20):
            n = number()
            if n > limit:
                raise ValueError("Invalid GGUF")
            return take(n)

        def skip(kind, depth=0):
            if kind in SIZES:
                f.seek(SIZES[kind], 1)
            elif kind == 8:
                f.seek(number(), 1)
            elif kind == 9 and depth < 2:
                item, count = number("<I"), number()
                if item in SIZES:
                    f.seek(SIZES[item] * count, 1)
                else:
                    for _ in range(count):
                        skip(item, depth + 1)
            else:
                raise ValueError("Invalid GGUF")

        if take(4) != b"GGUF" or number("<I") not in (2, 3):
            raise ValueError("Expected a GGUF model")
        number()
        for _ in range(number()):
            key, kind = text().decode(errors="replace"), number("<I")
            if key not in names:
                skip(kind)
                continue
            if kind != (8 if key == "general.architecture" else 4):
                raise ValueError("Invalid GGUF")
            found[key] = text().decode() if kind == 8 else number("<I")
            if len(found) == len(names):
                break
    if "general.architecture" not in found:
        raise ValueError("GGUF model has no architecture")
    return found


def label(root):
    """The fast label of a library folder, or None for an unlabelled one."""
    file = Path(root) / LABEL
    if not file.is_file():
        return None
    data = json.loads(file.read_text())
    if (
        not isinstance(data, dict)
        or data.get("mode") != FAST
        or not isinstance(data.get("architectures"), list)
        or data.get("sha256") != {n: gguf.sha(Path(root) / n) for n in BOUND}
    ):
        raise ValueError("Fast mode label does not match its libraries")
    return data


def keeps_scores_when_split(model, chip):
    """Whether exact mode may read the template's own beginning of a chat ahead."""
    facts = header(model, ("general.architecture", "general.file_type"))
    return SPLIT_EQUAL.get(chip, {}).get(facts["general.architecture"]) == facts.get("general.file_type", -1)


def choose(backend, variant, model, chip):
    """The mode for "auto" and a sentence that says why. chip is the name without "Apple", such as "M4 Max"."""
    root = Path(backend).resolve() / FAST
    if variant != "packed" or not root.is_dir():
        return "exact", "Exact mode: this installation has no fast mode."
    data = label(root)      # a changed library is an error here too
    facts = header(model, ("general.architecture", "general.file_type"))
    arch = facts["general.architecture"]
    want = TESTED.get(chip, {}).get(arch)
    if data is None or want is None or arch not in data["architectures"] or facts.get("general.file_type") != want:
        return "exact", f"Exact mode: fast mode was not tested with this {arch} file on this chip ({chip or 'unknown'})."
    return FAST, "Fast mode: it rounds numbers, so an answer can differ from exact mode. Its loss of quality was measured and is small. --mode exact turns it off."


def resolve(backend, variant, mode, model, allow_untested=False):
    """Pick the library folder for a mode. Never falls back to the other mode."""
    if mode not in MODES or type(allow_untested) is not bool:
        raise ValueError("Choose mode exact or fast")
    root = Path(backend).resolve()
    if mode == "exact":
        if allow_untested:
            raise ValueError("allow_untested applies to fast mode only")
        if label(root / variant) is not None:
            raise ValueError("This library is not exact. Select fast mode to use it")
        return root / variant
    if variant != "packed":
        raise ValueError("Fast mode has its own library. Do not select a variant")
    data = label(root / FAST) if (root / FAST).is_dir() else None
    if data is None:
        raise ValueError(
            "This backend has no fast mode. Install one with metalport gguf install-modes"
        )
    arch = architecture(model)
    if arch not in data["architectures"] and not allow_untested:
        raise ValueError(
            f"Fast mode has no quality test for {arch}. Use exact mode, "
            "or allow untested models explicitly"
        )
    return root / FAST


def _contents(root):
    """What every file of our own engine's folder holds. Hidden files are macOS's."""
    return {str(f.relative_to(root)): "-> " + os.readlink(f) if f.is_symlink() else gguf.sha(f)
            for f in sorted(root.rglob("*")) if (f.is_symlink() or f.is_file()) and f.name != OWN_LABEL and not f.name.startswith(".")}


def own(backend):
    """The folder of MetalPort's own engine. A missing or changed file is an error."""
    root = Path(backend).resolve() / OWN
    if not (root / OWN_LABEL).is_file():
        raise ValueError("it is not part of this installation")
    data = json.loads((root / OWN_LABEL).read_text())
    if not isinstance(data, dict) or data.get("engine") != OWN or not isinstance(data.get("sha256"), dict):
        raise ValueError("its label cannot be read")
    now = _contents(root)
    changed = sorted(n for n in {*now, *data["sha256"]} if now.get(n) != data["sha256"].get(n))
    if changed:
        raise ValueError("its files are damaged or changed: " + ", ".join(changed[:3]) + (f" and {len(changed) - 3} more" if len(changed) > 3 else ""))
    return root


def why_not_own(model, chip, macos):
    """Why auto does not take MetalPort's own engine for this model on this Mac, or None. It is asked before anything starts."""
    facts = header(model, ("general.architecture", "general.file_type"))
    arch = facts["general.architecture"]
    on = {line[:3]: line[3] for line in OWN_LINES}.get((chip, arch, facts.get("general.file_type")))
    if on is None:
        return f"it was not tested with this {arch} file on this chip ({chip or 'unknown'})"
    if not on:
        return f"it is not released yet for this {arch} file on this chip ({chip})"
    if macos < OWN_MACOS:
        return f"it was not tested before macOS {OWN_MACOS}"
    return None


def add_own(built, backend, models=None):
    """Put a build of MetalPort's own engine (validation/gguf/build_own.sh) into a backend that has none. Nothing else in it changes.
    models: a folder of Core ML models that only our own engine takes (Qwen4's). Some have names that llama.cpp's engine uses for models of another size, so our own gets a folder with its own set: the fast mode's, and these in front."""
    built, backend = Path(built), Path(backend)
    if label(backend / FAST) is None:
        raise ValueError("This backend has no fast mode, and our own engine needs it as the way back")
    if not (built / BOUND[2]).is_file() or not any((built / "kernels").glob("*.metal")):
        raise ValueError("Expected a folder made by build_own.sh")
    if (backend / OWN).exists():
        raise ValueError("This backend has an engine of our own already. Use a new directory")
    added = [] if models is None else sorted(Path(models).glob("*.mlmodelc"))
    if models is not None and (not added or not (backend / FAST / "share").is_dir() or (built / "share").exists()):
        raise ValueError("Expected a folder with Core ML models, a fast mode that has some too, and a build without any")
    with tempfile.TemporaryDirectory(dir=backend) as tmp:
        root = Path(tmp) / OWN
        shutil.copytree(built, root, symlinks=True)
        if added:
            shutil.copytree(backend / FAST / "share", root / "share")
        for model in added:
            shutil.rmtree(root / "share" / model.name, ignore_errors=True)
            shutil.copytree(model, root / "share" / model.name)
        (root / OWN_LABEL).write_text(json.dumps(dict(engine=OWN, sha256=_contents(root)), indent=2, sort_keys=True) + "\n")
        root.rename(backend / OWN)
    return backend


def install(exact, fast, out, *, stock=None, built_own=None, own_models=None, architectures=("muse-glimmer", "qwen4exp")):
    """Copy two built workers into one backend, and our own engine if it is given. Links and hashes stay as they were."""
    from .engine import LIBS, WORKER

    def library(path):
        path = Path(path)
        path = path / "packed" if (path / "packed").is_dir() else path
        gguf.check_binary(path, stock=False)
        if json.loads((path / (WORKER + ".json")).read_text()) != {
            n: gguf.sha(path / n) for n in (*LIBS, WORKER)
        }:
            raise ValueError("Engine library mismatch, rebuild the worker")
        return path

    exact, fast, out = library(exact), library(fast), Path(out)
    if label(exact) is not None:
        raise ValueError("The exact build is labelled fast")
    if gguf.sha(exact / BOUND[0]) == gguf.sha(fast / BOUND[0]):
        raise ValueError("Both modes would use the same Metal library")
    if stock is not None:
        gguf.check_binary(Path(stock), stock=True)
    if out.exists():
        raise ValueError("Use a new output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "backend"
        shutil.copytree(exact, root / "packed", symlinks=True)
        shutil.copytree(fast, root / FAST, symlinks=True)
        if stock is not None:
            shutil.copytree(stock, root / "stock", symlinks=True)
        data = dict(
            mode=FAST,
            architectures=sorted(architectures),
            sha256={n: gguf.sha(root / FAST / n) for n in BOUND},
        )
        (root / FAST / LABEL).write_text(json.dumps(data, indent=2, sort_keys=True))
        if built_own is not None:
            add_own(built_own, root, own_models)
        root.rename(out)
    return out
