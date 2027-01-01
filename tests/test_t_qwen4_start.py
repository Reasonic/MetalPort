"""The earlier start of Qwen4's checks, build_t_qwen4_start: the late input is written in time, once, and everything before it is sent first."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from validation.gguf import build_modes, build_t_qwen4_start as start

ROOT = Path(__file__).parents[1]
METAL = Path(os.environ.get("MP_TEST_METAL_SRC", ROOT / ".cache/qwen4-bench/iq4-60/llama.cpp-b13044/ggml/src/ggml-metal"))
LLAMA = METAL.parents[2]

SHIM = r"""
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define GGML_ASSERT(x) if (!(x)) { printf("line %d: %s\\n", __LINE__, #x); exit(1); }
enum { GGML_OP_NONE, GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_MAX_SRC = 4 };
struct ggml_tensor { int op = GGML_OP_ADD; char name[64] = ""; ggml_tensor * src[4] = {}, * view_src = nullptr; long ne[4] = {1, 1, 1, 1}; float * data = nullptr; size_t bytes = 4; };
struct ggml_cgraph { int n_nodes; ggml_tensor ** nodes; };
static size_t ggml_nbytes(const ggml_tensor * t) { return t->bytes; }
static std::vector<int> groups;     // groups[i]: steps that run together from step i on
static int ggml_metal_fusion_max(ggml_cgraph *, int i) { return groups[i]; }
static int writes = 0;
static void ggml_backend_tensor_set(ggml_tensor * t, const void * x, size_t, size_t n) { memcpy(t->data, x, n); ++writes; }
#define malloc(n) (float *) malloc(n)
@LATE@
int main() {
    srand(5);
    for (int round = 0; round < 3000; ++round) {
        const int n = 1 + rand()%900;
        std::vector<ggml_tensor> all(n); std::vector<ggml_tensor *> nodes(n);
        float value = 0;
        ggml_tensor input, view, table; input.op = GGML_OP_NONE; input.data = &value; snprintf(input.name, 64, "MTL0#mp_late_rows#0");
        view.view_src = &input; table.bytes = 2 << 20;
        groups.assign(n, 1);
        for (int i = 0; i < n; ) { const int k = std::min(1 + rand()%5, n - i); groups[i] = k; i += k; }
        for (int i = 0; i < n; ++i) { nodes[i] = &all[i]; if (rand()%9 == 0) { all[i].op = GGML_OP_MUL_MAT; all[i].src[0] = all[i].src[1] = &table; } }
        const int use = round%4 ? rand()%n : -1;
        if (use >= 0) for (int i = use; i < n; i += 1 + rand()%200) all[i].src[i == use ? 2 : 3] = rand()%2 ? &input : &view;
        ggml_cgraph graph = {n, nodes.data()}, * gf = &graph;
        static int token;
        if (use >= 0) mp_late_input("mp_late_rows", [](float * x, void * user) { *x = 7; GGML_ASSERT(user == &token); }, &token);
        struct { ggml_cgraph * gf; } context, * ctx = &context;
        const bool chunks = false; writes = 0;
@FIND@
        GGML_ASSERT(late_at == use);
        int covered = 0;
        std::vector<int> borders[2];
        ggml_tensor * const wanted = late;
        for (int pass = 0; pass < 2; ++pass) {        // first without a late input
        late = pass ? wanted : nullptr; covered = 0;
        for (int i0 = 0; i0 < gf->n_nodes; ) {
@LOOP@
            GGML_ASSERT(i1 > i0 && i0 == covered);
            for (int i = i0; i < i1; i += groups[i]) GGML_ASSERT(i + groups[i] <= i1);              // no group is cut
            borders[pass].push_back(i1);
            if (pass && use >= 0) GGML_ASSERT(i1 <= use ? value == 0 : value == 7);                         // written when it is needed, not sooner
            if (pass && use >= i0 && use < i1) GGML_ASSERT(i0 + groups[i0] > use || i0 == 0);               // what comes before was sent first
            covered = i0 = i1;
        }
        }
        // At most one border more, and no other one moves. Only a late input in or before the group of the first product (up to step 64) changes more.
        if (use >= 64 + 5) {
            std::vector<int> more;
            for (int b : borders[1]) if (std::find(borders[0].begin(), borders[0].end(), b) == borders[0].end()) more.push_back(b);
            GGML_ASSERT(more.size() <= 1 && borders[1].size() == borders[0].size() + more.size());
        }
        GGML_ASSERT(covered == n && writes == (use >= 0) && !mp_late.fill);
    }
    int a, b;
    mp_late_input("x", [](float *, void *) {}, &a); mp_late_input(nullptr, nullptr, &b); GGML_ASSERT(mp_late.fill);
    mp_late_input(nullptr, nullptr, &a); GGML_ASSERT(!mp_late.fill);
    puts("fine");
}
"""


@pytest.fixture(scope="module", params=["exact", "fast with pieces"])
def context(request):
    if not METAL.exists():
        pytest.skip("needs llama.cpp's source")
    raw = {str(p.relative_to(METAL)): p.read_text() for p in METAL.glob("**/*") if p.is_file()}
    return build_modes.patch_sources(raw, build_modes.EXACT if request.param == "exact" else "fastTileChain", pieces=request.param != "exact")[start.CONTEXT]


@pytest.mark.skipif(not shutil.which("clang++"), reason="needs clang++")
def test_the_late_input_is_written_once_and_what_comes_before_is_sent_first(context, tmp_path):
    def part(begin, end):
        at = context.index(begin)
        return context[at:context.index(end, at)]
    late = part("static struct { const char * name; void (*fill)", "static void mp_chain_note(").replace("__attribute__((visibility(\"default\"))) ", "")
    find = part("        ctx->gf = gf;\n        struct ggml_tensor * late", "        // the main thread encodes [0")
    loop = part("                const int n_nodes_chunk = chunks", "                id<MTLCommandBuffer> cmd_buf = [queue")
    code = SHIM.replace("@LATE@", late).replace("@FIND@", find).replace("@LOOP@", loop)
    (tmp_path / "late.cpp").write_text(code)
    subprocess.run(["clang++", "-std=c++17", "-O1", "-w", str(tmp_path / "late.cpp"), "-o", str(tmp_path / "late")], check=True)
    assert subprocess.run([str(tmp_path / "late")], capture_output=True, text=True).stdout == "fine\n"


def test_the_way_with_one_large_buffer_writes_it_as_well(context):
    at = context.index("        if (late && !now) mp_late_write(late);\n")
    assert context.index("            return GGML_STATUS_SUCCESS;\n        }\n") < at < context.index("            ctx->encode_async(n_cb);\n")


@pytest.mark.skipif(not LLAMA.exists(), reason="needs llama.cpp's source")
def test_llama_cpps_own_lookup_stays_for_prompts_and_as_the_way_back():
    text = start.graph((LLAMA / start.GRAPH).read_text())
    assert "ubatch.n_tokens <= 16 " in text and 'std::strstr(no, "EARLY")' in text
    assert "ggml_get_rows(ctx0, model.per_layer_tok_embd, rows)" in text and "inpL = build_inp_embd(model.tok_embd);" in text
