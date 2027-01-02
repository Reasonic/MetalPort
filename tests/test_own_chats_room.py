"""What the server gives our own engine for chats is enough for one chat: with the engine's own store (core/chats.h) and the sizes of the models' blocks, no chat is ever refused. No model and no chip needed."""
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
from metalport.gguf import modes

CORE = Path(__file__).parents[1] / "metalport/gguf/core"
# One life of a chat: the template's own beginning for all, then questions and answers up to the context, now and then back to an earlier place. Pieces of up to 4,096 tokens, fewer where room is short, as the worker does it
SOURCE = r"""
#include "chats.h"
#include <cstdio>
#include <cstdlib>
#include <random>
using around::Chats; using around::Piece; using around::Kind;
static uint64_t at;
static bool life(size_t limit, int context, const std::vector<Kind> & kinds, unsigned seed) {
    std::mt19937 r(seed);
    const auto any = [&](int a, int b) { return a + int(r()%unsigned(b - a + 1)); };
    Chats s(kinds, 256, limit, [](size_t) { return Piece{&at, ++at, nullptr}; }, [](Piece, size_t) {});
    std::vector<Chats::Copy> copies;
    std::vector<int32_t> text;
    for (int i = 0; i < 151; ++i) text.push_back(i);
    auto & all = *s.open(text, std::string(1, 0)).chat;
    if (s.room(all, 0, 151, copies) != Chats::Room::ready) return false;
    s.accept(all, text.data(), 151); s.point(all); all.fixed = true; s.rest(all);
    for (int turn = 0; turn < 12; ++turn) {
        if (turn && any(0, 3) == 0 && text.size() > 2000) text.resize(any(151, int(text.size())));
        const int left = context - 40 - int(text.size());
        if (left < 50) { text.resize(151 + any(0, context/2)); continue; }
        int n = any(0, 2) ? any(20, std::min(left, 3000)) : any(20, left);
        if (turn == int(seed%5)) n = left;
        for (int i = 0; i < n; ++i) text.push_back(int(r()%90000) + 1000);
        const auto got = s.open(text);
        auto & c = *got.chat;
        for (int given = got.kept; given < int(text.size());) {
            int count = std::min(got.fork > given ? got.fork - given : int(text.size()) - given, 4096);
            for (Chats::Room q; (q = s.room(c, 0, count, copies)) != Chats::Room::ready; count = std::max(1, count/2)) if (q == Chats::Room::later || count == 1) return false;
            copies.clear();
            s.accept(c, text.data() + given, count);
            given += count;
            if (given == int(text.size())) s.point(c);
            else if (given == got.fork) s.point(c, true);
        }
        for (int i = std::min(context - int(text.size()), any(1, 700)); i > 0; --i) {
            const int32_t t = int(r()%90000) + 1000;
            if (s.room(c, 0, 16, copies) != Chats::Room::ready) return false;
            copies.clear(); s.accept(c, &t, 1); text.push_back(t);
        }
        s.rest(c);
    }
    return true;
}
int main(int argc, char ** argv) {          // limit in MiB, context, seeds, then bytes a token and window of each kind. Prints how many lives had a refusal
    std::vector<Kind> kinds;
    for (int i = 4; i + 1 < argc; i += 2) kinds.push_back({size_t(atol(argv[i])), atoi(argv[i + 1])});
    int refused = 0;
    for (int s = 0; s < atoi(argv[3]); ++s) refused += !life(size_t(atol(argv[1])) << 20, atoi(argv[2]) + 32, kinds, s);
    printf("%d\n", refused);
}
"""
# Muse: 13 layers that see everything, 39 with a window, and the draft model's five. Qwen4: ten layers with attention, and its draft model's five
KINDS = {"muse-glimmer": (13 * 1024, 0, 39 * 1024, 2048, 20 * 1024, 2048), "qwen4exp": (10 * 2368, 0, 5 * 1024, 2048)}


@pytest.fixture(scope="module")
def life(tmp_path_factory):
    if not shutil.which("clang++"):
        pytest.skip("no compiler")
    folder = tmp_path_factory.mktemp("room")
    (folder / "life.cpp").write_text(SOURCE)
    subprocess.run(["clang++", "-O2", "-std=c++17", f"-I{CORE}", folder / "life.cpp", "-o", folder / "life"], check=True)
    return lambda mib, context, seeds, arch: int(subprocess.run([folder / "life", *map(str, (mib, context, seeds, *KINDS[arch]))], check=True, capture_output=True, text=True).stdout)


@pytest.mark.parametrize("context, seeds", [(512, 60), (2048, 60), (4096, 60), (8192, 60), (18432, 60), (40000, 20), (80000, 10), (131072, 6)])
@pytest.mark.parametrize("arch", list(KINDS))
def test_one_chat_is_never_refused_with_what_the_server_gives(life, arch, context, seeds):
    with patch.object(modes, "architecture", return_value=arch):
        least, _ = modes.room_for_a_chat("model", context)
    assert life(least, context, seeds, arch) == 0
    if context > 512:           # so this does find a limit that is too small. With 512 tokens the margin is larger than the chat
        assert life(least * 2 // 5, context, seeds, arch) > 0


def test_the_usual_limit_is_enough_for_the_usual_context(life):
    """Without an option nothing changes for it: Muse 1,024 MiB, Qwen4 667, which are the 700 MB of chats-mb.txt."""
    for arch in KINDS:
        with patch.object(modes, "architecture", return_value=arch):
            least, usual = modes.room_for_a_chat("model", 18432)
        assert least <= usual and life(usual, 18432, 20, arch) == 0


def test_the_limit_of_qwen4_is_the_one_beside_the_engine():
    """chats-mb.txt counts in millions of bytes, the server in MiB."""
    with patch.object(modes, "architecture", return_value="qwen4exp"):
        for context in (24_000, 24_300, 25_000, 25_800, 26_500):
            least, usual = modes.room_for_a_chat("model", context)
            assert usual * 2**20 <= 700e6 < (usual + 1) * 2**20 and (least > usual) == (context >= 25_000), (context, least)
