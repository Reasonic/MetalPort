"""Do the shaders of a built Metal library compile as an older macOS compiles them? Uses Apple's compiler on the CPU, no GPU work.

python -m validation.gguf.t_shader_versions LIBRARY [LIBRARY ...]
ggml compiles its shaders on the user's Mac from source. Their language is Metal 3.0 on macOS 13, 3.1 on 14, 3.2 on 15 and 4.0 on 26.
The sources are read from the library itself, and compiled with the macros that a Mac without a matrix unit gets.
This finds language features that are too new. It does not find faults of an older compiler or an older driver.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
import sys
import tempfile

VERSIONS = {"3.0": "macOS 13", "3.1": "macOS 14", "3.2": "macOS 15"}
TOOL = r"""
#import <Metal/Metal.h>
int main(int c, char ** v) { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    MTLCompileOptions * o = [MTLCompileOptions new];
    o.languageVersion = (MTLLanguageVersion) ((atoi(v[1]) << 16) + atoi(v[2]));
    o.preprocessorMacros = @{@"GGML_METAL_EMBED_LIBRARY": @"1", @"GGML_METAL_HAS_BF16": @"1"};
    NSError * e = nil;
    NSString * s = [NSString stringWithContentsOfFile:@(v[3]) encoding:NSUTF8StringEncoding error:&e];
    id<MTLLibrary> l = s ? [d newLibraryWithSource:s options:o error:&e] : nil;
    if (!l) { printf("%s\n", e.localizedDescription.UTF8String); return 1; }
    printf("%lu\n", (unsigned long) l.functionNames.count);
} }
"""


def sources(library):
    """The shader texts inside a library, by the name of their file."""
    library = Path(library).resolve()
    data, marks = library.read_bytes(), {}
    for address, name, end in re.findall(r"^([0-9a-f]+) \w _ggml_metallib_(\w+)_(start|end)$", subprocess.run(["nm", library], capture_output=True, text=True, check=True).stdout, re.M):
        marks.setdefault(name, {})[end] = int(address, 16)
    sections = [(int(a, 16), int(s, 16), int(o)) for a, s, o in re.findall(r"addr (0x[0-9a-f]+)\s+size (0x[0-9a-f]+)\s+offset (\d+)", subprocess.run(["otool", "-l", library], capture_output=True, text=True, check=True).stdout)]
    texts = {}
    for name, m in marks.items():
        base, _, offset = next(x for x in sections if x[0] <= m["start"] < x[0] + x[1])
        texts[name] = data[offset + m["start"] - base:offset + m["end"] - base].decode()
    return texts


def check(libraries, versions=VERSIONS, jobs=6):
    """{(library, version): {file: number of functions or the compiler's message}}"""
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "tool.m").write_text(TOOL)
        subprocess.run(["clang", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal", t / "tool.m", "-o", t / "tool"], check=True)
        work = []
        for i, library in enumerate(libraries):
            for name, text in sources(library).items():
                (t / f"{i}-{name}.metal").write_text(text)
                work += [(str(library), v, name, t / f"{i}-{name}.metal") for v in versions]

        def one(x):
            d = subprocess.run([t / "tool", *x[1].split("."), x[3]], capture_output=True, text=True)
            return x, int(d.stdout) if d.returncode == 0 else d.stdout.strip() or d.stderr.strip() or f"exit {d.returncode}"
        res = {}
        with ThreadPoolExecutor(jobs) as pool:
            for (library, v, name, _), got in pool.map(one, work):
                res.setdefault((library, v), {})[name] = got
        return res


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    bad = 0
    for (library, v), files in check(sys.argv[1:]).items():
        failed = {k: x for k, x in files.items() if not isinstance(x, int)}
        bad += len(failed)
        print(f"{library} as Metal {v} ({VERSIONS[v]}): {len(files) - len(failed)} of {len(files)} files, {sum(x for x in files.values() if isinstance(x, int))} functions")
        for k, x in failed.items():
            print(f"  {k}: " + " | ".join(l for l in x.splitlines() if "error" in l)[:600])
    raise SystemExit(bool(bad))
