"""Isolated builds for draft submission and exact host-selection experiments."""
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from metalport.gguf import engine,backend
from .build_moe import replace_once

MODES=("control","vectorselect","draftdevice","defercommit","deferread","pipeline")
def sources(mode):
    if mode not in MODES:raise ValueError(mode)
    folder=Path(engine.__file__).parent
    cpp=(folder/"engine.cpp").read_text()
    header=(folder/"qwen4_mtp.h").read_text()
    if mode in ("vectorselect","pipeline"):
        cpp="#ifdef __aarch64__\n#include <arm_neon.h>\n#endif\n"+cpp
        cpp=replace_once(cpp,"struct Context {",Path(__file__).with_name("select_scores.h").read_text()+"\nstruct Context {")
        a=cpp.index("        float top = -INFINITY;")
        b=cpp.index("        return best;",a)+len("        return best;")
        cpp=cpp[:a]+"        return mp_select_scores(logits,vocab);"+cpp[b:]
    if mode=="draftdevice":
        header=replace_once(header,"draft.init(m,cp,gpu);","draft.init(m,cp,true);")
    if mode in ("defercommit","pipeline"):
        header=replace_once(header,"        llama_synchronize(draft.ctx.get());\n    }\n};","    }\n};")
    if mode=="deferread":
        cpp=replace_once(cpp,"        llama_synchronize(target.ctx.get());","")
    return cpp,header

def build(source,control,dest,mode):
    source=Path(source).resolve()
    if any(backend.sha(source/k)!=sha for k,sha in engine.HEADERS.items()):
        raise ValueError("Expected pinned b13044 headers")
    src=Path(control)/"packed"
    manifest=json.loads((src/(engine.WORKER+".json")).read_text())
    if manifest!={k:backend.sha(src/k) for k in (*engine.LIBS,engine.WORKER)}:
        raise ValueError("Invalid source manifest")
    cpp,header=sources(mode)
    if dest.exists():raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root=Path(tmp)
        folder=root/"worker"
        # The b13044 loader requires the SONAME and full library name to
        # identify the same file. Preserve internal library aliases.
        backend.check_binary(src,stock=False)
        for path in src.iterdir():
            if path.is_symlink() and (path.readlink().is_absolute() or
                                      path.resolve().parent != src.resolve()):
                raise ValueError("Expected internal relative library aliases")
        shutil.copytree(src,folder/"packed",symlinks=True)
        if (Path(control)/"stock").is_dir():
            (folder/"stock").symlink_to((Path(control)/"stock").resolve(),target_is_directory=True)
        lib=folder/"packed"
        exe=lib/engine.WORKER
        if exe.is_symlink() or (lib/(engine.WORKER+".json")).is_symlink():
            raise ValueError("Expected regular worker and manifest")
        backend.check_binary(lib,stock=False)
        (root/"engine.cpp").write_text(cpp)
        (root/"qwen4_mtp.h").write_text(header)
        for name in ("proposal_route.h", "engine_plugins.h", "chat_memory.h"):
            shutil.copy2(Path(engine.__file__).with_name(name),root)
        planes = b"mp_prepare_q8" in (lib/"libggml-metal.1.dylib").read_bytes()
        subprocess.run(["clang++","-O3","-std=c++17","-Wno-deprecated-declarations",
            *[f"-I{source/p}" for p in ("include","common","vendor","vendor/sheredom","ggml/include")],
            root/"engine.cpp","-L",lib,"-lllama-common","-lllama","-lggml","-lggml-base","-lggml-cpu",
            *(["-DMP_LOAD_Q8", "-lggml-metal"] if planes else []),
            "-Wl,-rpath,@loader_path","-o",exe],check=True)
        manifest[engine.WORKER]=backend.sha(exe)
        (lib/(engine.WORKER+".json")).write_text(json.dumps(manifest,sort_keys=True))
        folder.rename(dest)
