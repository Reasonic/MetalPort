import pytest

from validation.gguf import build_t_expert_worker as build


@pytest.mark.parametrize("mode", [m for m in build.MODES if not m.startswith("safe")])
def test_only_the_chunk_size_changes(mode):
    base, header = build.decode.sources("fastpick") if mode.endswith("pick") else (
        (build.Path(build.engine.__file__).parent / "engine.cpp").read_text(), (build.Path(build.engine.__file__).parent / "qwen4_mtp.h").read_text())
    cpp, same = build.sources(mode)
    assert (same == header) == ("feed" not in mode)
    if "feed" in mode:   # the tail batch always feeds the head, and only prefill changes
        assert same.count("const bool feed") == 1 and same.index("const bool feed") > same.index("double prefill(")
    changed = [(a, b) for a, b in zip(base.splitlines(), cpp.splitlines()) if a != b]
    assert len(cpp.splitlines()) == len(base.splitlines())
    assert len(changed) == (2 if "join" in mode else 1 if "wide4" in mode else 3)
    assert ("{4}" if "join" in mode else "{2052,4}") in cpp


def test_safe_pieces_in_cpp_match_and_keep_small_ones(tmp_path):
    """Compile the patched loop itself and compare it with pieces() at every length."""
    import subprocess
    cpp, _ = build.sources("safe4")
    loop = cpp[cpp.index("    std::vector<int> stops;"):cpp.index("    const int rows=int(")] + cpp[cpp.index("    std::vector<int> ends;\n    for (int i=0; i<n;)"):cpp.index("    ProposalSource * stateful")]
    source = tmp_path / "loop.cpp"
    source.write_text("#include <algorithm>\n#include <cstdio>\n#include <vector>\nint main() { const bool hybrid = true, rounded = false, halves = false; const int keep = 4, cap = 0, shared_cap = 0; for (int n=1; n<=13000; ++n) {\n"
                      + loop + 'for (int e: ends) std::printf("%d ", e); std::puts(""); } }')
    subprocess.run(["clang++", "-std=c++17", "-O1", source, "-o", tmp_path / "loop"], check=True)
    rows = subprocess.run([tmp_path / "loop"], capture_output=True, text=True, check=True).stdout.splitlines()
    for n, row in enumerate(rows, 1):
        got = list(map(int, row.split()))
        assert got == build.pieces(n) and got[-1] == n
        old = [0] + build.pieces(n, 10**9)   # nothing merged: exactStack's own pieces
        assert set(got) <= set(old) and all(b - a <= 4096 for a, b in zip([0] + got, got))
        for a, b in zip(old, old[1:]):
            if b - a < 512:
                assert b in got and (a == 0 or a in got)   # a small piece stays alone
        if n > 4:
            assert n - 4 in got
    assert build.pieces(16384) == [4096, 8192, 12288, 16380, 16384]
    assert build.pieces(4101) == [2045, 2049, 4097, 4101]


@pytest.mark.parametrize("mode", ["chainsafe", "longsafe"])
def test_chain_keeps_everything_but_the_pieces(mode):
    from validation.gguf import build_t_expert_chain as chain
    cpp, header = chain.sources(mode)
    old, same = chain.cycle.sources(chain.MODES[mode])
    assert header == same and "ends.swap(merged);" in cpp and "if (!rounded || !stops.empty()) ends.swap(merged);" in cpp and "cp.n_ubatch = 4096;" in cpp
    start, stop = "    std::vector<int> ends;\n", "    ProposalSource * stateful"
    assert cpp[cpp.index(stop):] == old[old.index(stop):]
    assert cpp[:cpp.index("    const int rows=int(llama_n_rs_seq")].replace("n_ubatch = 4096", "n_ubatch = 2048", 1) == old[:old.index(start)]
