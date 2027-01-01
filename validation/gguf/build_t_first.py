"""museFirst: the first token of a short Muse question sooner. On top of build_t_muse_halves and what follows it in build_modes --pieces. NOT bit-exact.

On an M5 a 190-token question got slower (583 to 674 ms), so the engine uses it there from 350 tokens on, with models of its own in the folder m5.

A short prompt is read in one piece. The Neural Engine had no share of it: its models were made for 640 and 1,024 tokens, and a model takes the same
time however few tokens it gets. Here it has models of its own for up to 128, 256, 384 and 512 tokens. They take fewer rows than the large ones,
because loading the weights (about 54 GB/s) is most of the work for so few tokens. The processor and the GPU do the other rows. All three then need
about the same time. The numbers are those of build_t_muse_halves: INT8 x INT8 with one scale for a token and for a row, large columns apart.
Only the weights that such a product needs are unpacked, not those that a larger piece would use too.
MP_FIRST=0 turns it off, MP_FIRST=2 waits until the models are loaded, MP_FIRST_LEAST=350 keeps shorter prompts as they were, MP_FIRST_CORES=4608,1536 sets the processor's rows for trials. Without the models nothing changes.
"""
import os
from pathlib import Path
import shutil
import subprocess

from . import build_t_m2_prompt as m2, build_t_muse_halves as halves
from .build_moe import replace_once
from .build_prefill import HOST

# Most tokens: rows of the Neural Engine for 6,656 x 19,968 and 19,968 x 6,656, in blocks of 256.
SIZES = {128: (7680, 2560), 256: (8960, 2816), 384: (10752, 3328), 512: (11520, 3584)}
M5_SIZES = {128: (7680, 2560), 256: (9728, 3072), 384: (11264, 3584), 512: (11520, 3840)}         # its graphics chip and its Neural Engine have other speeds
LEAST = 65          # tokens
CORES = 4608, 1536        # rows of the processor

LEVEL = r"""// Models for short prompts, see build_t_first. macOS compiles a model at its first use on a Mac, which takes seconds. So all of them are loaded
// in the background from the first prompt on, and a prompt whose model is not ready yet is read as before. MP_FIRST=2 waits, for tests.
static int mp_first_on(void) { static int on = -1; if (on < 0) { const char * v = getenv("MP_FIRST"); on = v ? atoi(v) : 1; } return on; }
static const int mp_first_sizes[] = {@SIZES@};
// Shorter prompts are read as before, and models that only they would use are not loaded.
static int mp_first_least(void) { static int least = 0; if (!least) { const char * v = getenv("MP_FIRST_LEAST"); least = MAX(v ? atoi(v) : 0, @LEAST@); } return least; }
enum { MP_FIRST_SIZES = sizeof(mp_first_sizes)/sizeof(mp_first_sizes[0]) };
static void mp_first_load(id<MTLDevice> device, const char * folder, int columns, int rows, const struct mp_share_side * large) {
    static dispatch_queue_t queue;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ queue = dispatch_queue_create("mp-first", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0)); });
    for (int i = 0; i < MP_FIRST_SIZES; ++i) {
        struct mp_share_side * s = &mp_share_sides[4 + 2*i + (columns > 8192)];
        s->tried = true;
        s->columns = columns;
        if (mp_first_sizes[i] < mp_first_least()) continue;
        dispatch_async(queue, ^{ @autoreleasepool {
            char name[16];
            snprintf(name, sizeof(name), "-%d", mp_first_sizes[i]);
            const bool ready = mp_share_load(s, large, device, columns, rows, folder, name);
            __atomic_store_n(&s->ready, ready, __ATOMIC_RELEASE);
        } });
    }
    if (mp_first_on() == 2) dispatch_sync(queue, ^{});
}
// Returns the side for so many tokens, or NULL.
static struct mp_share_side * mp_first_side(id<MTLDevice> device, const char * folder, int columns, int rows, int tokens, const struct mp_share_side * large, int * index) {
    if (!mp_first_on() || !large->ready) return NULL;
    if (!mp_share_sides[4 + (columns > 8192)].tried) mp_first_load(device, folder, columns, rows, large);
    if (tokens < mp_first_least()) return NULL;
    for (int i = 0; i < MP_FIRST_SIZES; ++i) if (tokens <= mp_first_sizes[i]) {
        *index = 4 + 2*i + (columns > 8192);
        struct mp_share_side * s = &mp_share_sides[*index];
        if (__atomic_load_n(&s->ready, __ATOMIC_ACQUIRE) && s->tokens >= tokens) return s;
    }
    return NULL;
}
"""
OPEN = """    {
        int index = 0;
        struct mp_share_side * t = mp_first_side(encoder->cmd.device, folder, columns, rows, tokens, &mp_share_sides[columns > 8192], &index);
        if (t && !pieces && t->idle + t->rows + t->cores <= rows) { s = t; area->index = index; alone = false; }
    }
"""

def apply(src):
    src = dict(src)
    count = 4 + 2*len(SIZES)
    code = src[m2.DEVICE]
    code = replace_once(code, "} mp_share_sides[4];", "} mp_share_sides[%d];" % count)
    code = replace_once(code, "int columns, int rows, const char * folder) {\n    if (@available(macOS 26, *)) {\n        NSError * error = nil;\n        NSURL * path",
                        "int columns, int rows, const char * folder, const char * size) {\n    if (@available(macOS 26, *)) {\n        NSError * error = nil;\n        NSURL * path")
    code = replace_once(code, 'folder, columns, rows, like ? "-small" : ""]', "folder, columns, rows, size]")
    code = replace_once(code, "small ? s : NULL, encoder->cmd.device, columns, rows, folder)", 'small ? s : NULL, encoder->cmd.device, columns, rows, folder, small ? "-small" : "")')
    # The processor has other rows in a short prompt. The weights are kept in the same memory.
    code = replace_once(code, '        const char * trial = getenv("MP_SHARE_CORES");', '        const bool shorter = size[0] == \'-\' && size[1] != \'s\';\n        const char * trial = getenv(shorter ? "MP_FIRST_CORES" : "MP_SHARE_CORES");')
    mark = "        if (trial) sscanf(trial,"
    code = replace_once(code, mark, "        if (shorter) { more[0] = %d; more[1] = %d; }\n" % CORES + mark)
    code = replace_once(code, "&more[0], &more[1]);\n", "&more[0], &more[1]);\n        if (shorter && !like->cores) more[0] = more[1] = 0;\n")
    code = replace_once(code, "        else for (int i = 0; i < (large ? 2 : MP_SHARE_MATRICES); ++i) {", "        const int most_rows = all ? MAX(all, MIN(large ? %d : %d, rows - whole)) : 0;\n        if (!like) for (int i = 0; i < (large ? 2 : MP_SHARE_MATRICES); ++i) {" % CORES[::-1])
    code = replace_once(code, "[device newBufferWithLength:(size_t) (M + all)*4 ", "[device newBufferWithLength:(size_t) (M + most_rows)*4 ")
    code = replace_once(code, "(posix_memalign((void **) &m->packed, 16384, (size_t) all*columns) || !(m->core = [device newBufferWithLength:(size_t) all*columns options", "(posix_memalign((void **) &m->packed, 16384, (size_t) most_rows*columns) || !(m->core = [device newBufferWithLength:(size_t) most_rows*columns options")
    mark = "bool mp_share_open(ggml_metal_encoder_t encoder,"
    code = replace_once(code, mark, LEVEL.replace("@SIZES@", ", ".join(map(str, SIZES))).replace("@LEAST@", str(LEAST)) + mark)
    first = code.index(mark)
    text = code[first:]
    text = replace_once(text, "    const bool alone = tokens <", "    bool alone = tokens <")
    text = replace_once(text, "    if (alone && (tokens < few || !mp_cores_ready())) return false;\n", "    if (alone && tokens < MIN(few, %d)) return false;\n" % LEAST)
    text = replace_once(text, "    if (!s->ready || s->idle", OPEN + "    if (alone && (tokens < few || !mp_cores_ready())) return false;\n    if (!s->ready || s->idle")
    src[m2.DEVICE] = code[:first] + text
    host = src[HOST]
    host = replace_once(host, "inputs[4][MP_SHARE_INPUTS]", "inputs[%d][MP_SHARE_INPUTS]" % count)
    host = replace_once(host, "&mp_share_area::inputs, 3, inputs)", "&mp_share_area::inputs, ~0, inputs)")
    # A prompt in one piece uses its weights once, so the rows that another piece might need stay packed.
    host = replace_once(host, "if (places[i].key == key && !(places[i].part && !a.alone))", "if (places[i].key == key && places[i].part <= a.idle)")
    host = replace_once(host, "places[oldest] = {key, all.turn, a.alone && mine == &mp_share_area::matrix};      // part: only the processor's rows are there",
                        "places[oldest] = {key, all.turn, mine != &mp_share_area::matrix || (all.pieces && !a.alone) ? 0 : a.idle};      // part: the first row of weights that is there")
    host = replace_once(host, "uint64_t used = 0; bool part = false, early = false; }", "uint64_t used = 0; int part = 0; bool early = false; }")
    host = replace_once(host, "    mp_share_steps whole() const { auto v = *this;", "    mp_share_steps whole() const { auto v = *this; if (!v.shared) return v;")
    host = replace_once(host, "    int skip = 0;       // rows in weights and scales before these\n", "    int skip = 0;       // rows in weights and scales before these\n    size_t ahead = 0;       // bytes in the memory of the weights before these\n    bool shared = true;     // do other pieces of the prompt use the same weights?\n")
    host = replace_once(host, "            v.skip = a.idle + (p ? a.rows - a.cores : 0);\n", "            v.skip = a.idle + (p ? a.rows - a.cores : 0);\n            v.ahead = p ? 0 : size_t(a.idle)*K;\n")
    first = host.index("    void unpack(ggml_metal_op_t ctx) const {")
    last = host.index("\n", first)
    line = host[first:last]
    if line.count("{a.weights, 0}") != 2:
        raise ValueError("unpack has changed")
    host = host[:first] + line.replace("{a.weights, 0}", "{a.weights, ahead}") + host[last:]
    host = replace_once(host, "    share.thin = mp_share_all.thin == x;\n", "    share.thin = mp_share_all.thin == x;\n    share.shared = mp_share_all.pieces && !area.alone;\n")
    host = replace_once(host, "places[oldest] = {w->data, ++all.turn, false, true};", "places[oldest] = {w->data, ++all.turn, all.pieces ? 0 : a.idle, true};\n        share.shared = all.pieces;")
    src[HOST] = host
    return src


def names():
    return tuple(f"{columns}x{rows}-{size}.mlmodelc" for size in SIZES for columns, rows in ((6656, 19968), (19968, 6656)))


def complete(folder):
    """Does this folder have all models for both chips?"""
    return all((Path(folder) / part / name).is_dir() for part in ("", "m5") for name in (*halves.NAMES, *names()))


def both(folder, tool):
    """All models for short prompts: those of the M4 Max in this folder, which has the four of build_t_muse_halves, and a full set for the M5 in its folder m5."""
    models(folder, tool)
    for name in halves.NAMES:
        shutil.copytree(Path(folder) / name, Path(folder) / "m5" / name)
    models(Path(folder) / "m5", tool, M5_SIZES)


def models(folder, tool, sizes=None):
    """The Core ML models for short prompts of one chip. tool: a folder with the built t_muse_ane."""
    folder, tool = Path(folder).resolve(), Path(tool).resolve()
    for size, rows in (sizes or SIZES).items():
        for columns, total, whole, part in ((6656, 19968, 15360, rows[0]), (19968, 6656, 5120, rows[1])):
            env = {**os.environ, "MP_SHAPE": f"{columns},{whole}", "MP_USE": str(part), "MP_TOKENS": str(size), "MP_KEEP": str(folder / f"{columns}x{total}-{size}.mlmodelc")}
            print(subprocess.run([tool / "t_muse_ane", tool, "pack"], env=env, check=True, text=True, capture_output=True).stdout, end="")
