"""The depth rule with the times measured for Muse Glimmer on an M2. Needs a C++ compiler, no model and no GPU."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CXX = shutil.which("clang++") or shutil.which("g++")
MAIN = r"""
#include "draft_depth.h"
#include <cstdio>
#include <string>
// ms for 1 to 16 rows. From row 9 the kernels need a second pass over the weights, unless wide is given.
static DraftDepth m2(double wide = 766) {
    DraftDepth d;
    d.check = {0,164,295,300,303,305,307,310,313};
    for (int i=0; i<8; ++i) d.check.push_back(wide+5*i);
    d.draft = 109; d.feed = 5; d.brief = 7; d.brief_draft = 52;
    d.reset();
    return d;
}
static void cycle(DraftDepth & d, double p, bool right) {
    if (!d.wanted()) return;
    const int k = d.choose(std::vector<double>(d.size(15,15),p),15);
    d.learn(right ? k+1 : 1);
}
int main(int, char ** v) {
    const std::string what = v[1];
    if (what == "hard") {               // an easy passage, then a draft that is only half sure
        auto d = m2();
        for (int i=0; i<20; ++i) cycle(d,.999,true);
        d.wanted(); d.size(15,15);
        std::printf("%d",d.choose({.6,.5,.5,.4,.4,.4,.4},15));
    } else if (what == "hopeless") {    // nothing worth checking
        auto d = m2(); d.wanted(); d.size(15,15);
        std::printf("%d",d.choose({.05,.05,.05,.05,.05,.05,.05},15));
    } else if (what == "all") {         // the same draft and a half sure one with all set, then nothing but misses
        auto d = m2(); d.all = true; d.wanted(); d.size(15,7);
        std::printf("%d ",d.choose({.05,.05,.05,.05,.05,.05,.05},7));
        d.learn(1); int plain = 0;
        for (int i=0; i<200; ++i) { if (!d.wanted()) { ++plain; continue; } d.choose(std::vector<double>(d.size(15,7),.9),7); d.learn(1); }
        std::printf("%d",plain > 150);
    } else if (what == "sizes") {       // start, after misses, after hits, and after hits where 9 rows are cheap
        auto a = m2(), b = m2(), c = m2(), e = m2(430);
        for (int i=0; i<20; ++i) { cycle(b,.5,false); cycle(c,.999,true); cycle(e,.999,true); }
        std::printf("%d %d %d %d",a.size(15,15),b.size(15,15),c.size(15,15),e.size(15,15));
    } else if (what == "copied") {      // the same after hits that did not come from the draft
        auto a = m2(430), b = m2(430);
        for (int i=0; i<20; ++i) { cycle(a,.5,false); cycle(b,.5,false); }
        for (int i=0; i<20; ++i) b.copied(16,15);
        std::printf("%d %d %d",a.size(15,15),b.size(15,15),a.cycles==b.cycles);
    } else if (what == "one") {         // no short pass, a limit below it, and a request that checks at most 7
        auto a = m2(), b = m2(), e = m2(430); a.brief = 0; for (int i=0; i<20; ++i) cycle(e,.999,true);
        std::printf("%d %d %d",a.size(15,15),b.size(5,5),e.size(15,7));
    } else if (what == "pause") {       // always wrong: most tokens must be made without a draft
        auto d = m2(); int plain = 0;
        for (int i=0; i<200; ++i) { if (!d.wanted()) { ++plain; continue; } d.choose(std::vector<double>(d.size(15,15),.9),15); d.learn(1); }
        std::printf("%d",plain > 150);
    } else if (what == "tree") {        // candidates by depth and pick: a sure passage, an unsure first guess, and a hopeless draft
        const auto show = [](std::vector<DraftDepth::Guess> t) { std::string s; for (auto & g : t) s += std::to_string(g.parent)+":"+std::to_string(g.depth)+":"+std::to_string(g.pick)+" "; std::printf("%s|",s.c_str()); };
        auto a = m2(), b = m2(), c = m2(), e = m2();
        show(a.grow([](int, int) { return std::vector<double>{.01,.98}; },7));
        show(b.grow([](int depth, int pick) { return depth==0 ? std::vector<double>{.5,.45,.01} : depth<4 ? std::vector<double>{pick ? .1 : .9,pick ? .9 : .05} : std::vector<double>{}; },7));
        show(c.grow([](int, int) { return std::vector<double>{.02,.01}; },7));
        show(e.grow([](int, int) { return std::vector<double>{.9}; },3));
    } else if (what == "level") {       // 16 rows cost about as much as 2, or half as much again
        for (double step : {2., 5.}) {
            DraftDepth d; d.check = {0,100}; for (int i=0; i<15; ++i) d.check.push_back(120+step*i);
            d.draft = 20; d.feed = 1; d.brief = 7; d.brief_draft = 15; d.reset();
            for (int i=0; i<20; ++i) cycle(d,.5,false);
            d.wanted();
            const int size = d.size(15,15);
            std::printf("%d %d ",size,int(d.grow([](int, int) { return std::vector<double>{.3,.05}; },15).size()));
        }
    } else if (what == "soft") {        // five guesses by the draft's own probabilities and by flattened ones. Without a choice: where every check costs the same, and where not
        for (int soften : {0, 1, -1, -2}) {
            DraftDepth d; d.check = {0,100}; for (int i=0; i<15; ++i) d.check.push_back(120+(soften<-1 ? 4*i : 0));
            d.draft = 20; d.feed = 1; d.soften = soften; d.reset(); d.wanted(); d.size(15,15);
            for (auto & g : d.grow([](int depth, int) { return depth ? std::vector<double>{.75,.25} : std::vector<double>{.8,.2}; },5)) std::printf("%d:%d ",g.depth,g.pick);
            std::printf("|");
        }
    } else if (what == "price") {       // after hard text on an M4 Max, a draft whose fourth to seventh token do not pay. Then a sure one
        DraftDepth d; d.check = {0,14.5,16.5,17.9,19.1,20.8,22.4,24,25.6}; d.draft = 4.2; d.feed = 1.2; d.reset();
        for (int i=0; i<20; ++i) { d.wanted(); d.choose(std::vector<double>(7,.6),7); d.learn(1+i%3); }
        std::printf("%d ",d.choose({.7,.6,.5,.4,.4,.4,.4},7));
        std::printf("%d",d.choose({.99,.99,.99,.99,.99,.99,.99},7));
    } else if (what == "follow") {      // checks of 2 and 4 rows took twice and half as long as at load, those of 1 row were seen too rarely
        auto d = m2(); d.check.resize(9); d.follow(); std::printf("%.0f ",d.check[2]);
        for (int turn=0; turn<12; ++turn) {
            for (int i=0; i<9; ++i) { d.observe(2,i==4 ? 9000 : 590); d.observe(4,150); d.observe(0,57); }
            d.observe(1,5); d.observe(1,-1); d.observe(1,NAN); d.observe(99,5);
            const double before = d.check[2];
            d.reset();                  // a new request alone changes nothing
            if (d.check[2]!=before) std::printf("changed ");
            d.follow();
            if (!turn) std::printf("%.0f ",d.check[2]);
        }
        std::printf("%.0f %.0f %.0f %.0f %.0f %.0f ",d.check[1],d.check[2],d.check[3],d.check[4],d.check[8],d.brief_draft);
        for (int turn=0; turn<9; ++turn) { for (int i=0; i<9; ++i) for (int r=0; r<9; ++r) if (r!=1) d.observe(r,1e6); d.follow(); }
        std::printf("%d",d.possible());
    } else if (what == "words") {       // the text, then rare tokens one by one, then the text again
        DraftWords w; std::vector<int> t(300,42); const auto word = [](int id) { return id<248000; };
        std::printf("%d %d ",w.choose(t,248320,word),w.choose(t,201088,word));
        w = {}; t.push_back(200000); t.push_back(248045);
        std::printf("%d ",w.choose(t,248320,word));
        int rare = 0; while (w.choose(t,248320,word)) { t.push_back(150000); ++rare; }
        int back = 0; while (!w.choose(t,248320,word)) { t.push_back(7); ++back; }
        std::printf("%d %d %d",rare,back,DraftWords{}.choose(std::vector<int>{150000,150000},248320,word));
    } else {                            // the same history gives the same depths, also in a used worker
        auto run = [](DraftDepth & d) { std::string s; d.reset(); for (int i=0; i<60; ++i) {
            if (!d.wanted()) { s += "."; continue; }
            const int n = d.size(15,15), k = d.choose(std::vector<double>(n,i%3 ? .95 : .4),15); s += char('a'+k); d.learn(1+(i*7)%(k+1)); } return s; };
        auto a = m2(), b = m2(); run(b); std::printf("%d",run(a) == run(b));
    }
}
"""


@pytest.fixture(scope="module")
def rule(tmp_path_factory):
    if not CXX:
        pytest.skip("no C++ compiler")
    out = tmp_path_factory.mktemp("rule")
    (out / "main.cpp").write_text(MAIN)
    subprocess.run([CXX, "-std=c++17", "-I", ROOT / "metalport/gguf", out / "main.cpp", "-o", out / "main"], check=True)
    return lambda what: subprocess.run([out / "main", what], check=True, capture_output=True, text=True).stdout


def test_a_half_sure_draft_is_checked_after_an_easy_passage(rule):
    # The rule once priced time at the recent speed, so it threw such drafts away: 7.7 instead of 9 tokens/s on code.
    assert int(rule("hard")) >= 3


def test_a_hopeless_draft_is_not_checked(rule):
    assert rule("hopeless") == "0"


def test_checking_all_still_pauses(rule):
    assert rule("all") == "7 1"


def test_the_pass_fits_the_text_and_the_chip(rule):
    start, misses, hits, cheap = map(int, rule("sizes").split())
    assert (start, misses, hits, cheap) == (7, 7, 7, 15)


def test_right_guesses_from_elsewhere_also_make_the_next_pass_full(rule):
    assert rule("copied") == "7 15 1"


def test_without_a_short_pass_the_limit_is_kept(rule):
    assert rule("one") == "15 5 7"


def test_a_useless_draft_pauses(rule):
    assert rule("pause") == "1"


def test_rows_that_do_not_pay_are_not_checked(rule):
    """The old price took all seven here: 25.6 instead of 17.9 ms for a third of a token more."""
    unsure, sure = map(int, rule("price").split())
    assert 1 <= unsure <= 4 and sure == 7


def test_the_times_follow_the_requests(rule):
    unseen, half, one, two, three, four, eight, brief, still = map(int, rule("follow").split())
    assert unseen == 295 and abs(half - 295 * 2 ** .5) <= 1         # nothing seen, then halfway there
    assert abs(two - 590) <= 1 and abs(four - 150) <= 1 and brief == 26      # the draft pass took half as long, too
    assert abs(one - 164 * 2) <= 1 and 250 < three < 340 and abs(eight - 156) <= 1        # like the nearest widths that were seen
    assert still == 1           # times that say drafting never pays are not believed for good


def test_rare_tokens_bring_back_the_whole_vocabulary(rule):
    few, small, marks, rare, back, short = map(int, rule("words").split())
    assert few == marks == 98304 and small == 0 == short       # Muse's vocabulary is too small to pay
    assert rare == 3 and 185 < back < 192       # with the one before, four rare tokens end it, and all but one must be gone before it returns


def test_the_same_history_gives_the_same_depths(rule):
    assert rule("same") == "1"


def test_a_tree_follows_the_draft(rule):
    sure, unsure, hopeless, short, _ = rule("tree").split("|")
    assert sure.split() == [f"{i - 1}:{i}:1" for i in range(7)]          # a chain of the better candidate
    rows = [tuple(map(int, x.split(":"))) for x in unsure.split()]
    assert len(rows) == 7 and [d for _, d, _ in rows] == sorted(d for _, d, _ in rows)
    assert [pick for parent, _, pick in rows if parent < 0] == [0, 1]           # both candidates of the unsure position
    for i, (parent, depth, _) in enumerate(rows):
        assert parent < i and (depth == 0) == (parent < 0) and (parent < 0 or rows[parent][1] == depth - 1)
    assert hopeless == "" and len(short.split()) == 3


def test_a_check_that_costs_the_same_at_any_size_is_always_full(rule):
    level = list(map(int, rule("level").split()))
    assert level[:2] == [15, 15] and level[2] == 7 and level[3] < 15


def test_flattened_probabilities_put_a_second_word_before_the_fifth_of_a_chain(rule):
    plain, soft, level, steps, _ = rule("soft").split("|")
    assert plain.split() == ["0:0", "1:0", "2:0", "3:0", "4:0"]
    assert soft.split() == ["0:0", "0:1", "1:0", "2:0", "3:0"]
    assert level == soft and steps == plain         # without a choice only where every check costs about the same
