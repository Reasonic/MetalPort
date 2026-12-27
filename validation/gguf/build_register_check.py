"""MPP compatibility check. Record only bounded Metal compiler errors on failure."""
from . import build_q5_register_input as original
from .build_moe import build_variants, replace_once

DEVICE = "ggml-metal-device.m"
HASHES = {**original.HASHES, DEVICE: "c02cf1fa17e8a62c079658840b316ca774e0a9f567ac9ca0320c2ce44aed9087"}
MODES = ("control", "registerCheck")

# Preserve an error across destruction of the engine's temporary stderr file.
# Only the benchmark directory can receive the diagnostics. Never overwrite.
ERROR = r"""
                if (error) {
                    for (NSString * entry in [error.localizedDescription componentsSeparatedByString:@"\n"]) {
                        if ([entry rangeOfString:@"error:"].location == NSNotFound) continue;
                        FILE * report = fopen(".cache/m5max/registerCheck-compile.txt", "wx");
                        if (report) {
                            fprintf(report, "%.400s\n", entry.UTF8String);
                            fclose(report);
                        }
                        break;
                    }
                }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "control":
        return original.patch_sources(raw, "control")
    src = original.patch_sources(raw, "q5RegisterInput")
    s = src[original.MATMUL]
    # Avoid requiring an instance method on a mutable local as an integral
    # constant expression. Keep the original path when storage is replicated.
    s = replace_once(s, 'static_assert(rhs.get_capacity()*NUM_THREADS == NRA*64, "Q5 register panel duplicates or pads weights");',
                     "if (rhs.get_capacity()*NUM_THREADS == NRA*64) {")
    s = replace_once(s, "        acc.store(dest);\n        return;", "        acc.store(dest);\n        return;\n        }")
    src[original.MATMUL] = s
    device = src[DEVICE]
    for marker in ("lib = [device newLibraryWithSource:src options:options error:&error];",
                   "library = [device newLibraryWithSource:src options:options error:&error];"):
        device = replace_once(device, marker, marker+ERROR)
    src[DEVICE] = device
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
