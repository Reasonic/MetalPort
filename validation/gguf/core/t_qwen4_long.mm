// t_qwen4_long CORE_FOLDER MODEL.gguf TOKENS [LENGTH ...]: Qwen4's long prompts with two pieces under way (Exp::read_together), against the pieces one after the other. TOKENS: a text's tokens as numbers.
// PARTS, all without a list:
//   bits    all products on the GPU, two pieces in turns: scores, everything that the chat keeps, and the next token's scores have to be the same bits as today's way gives. In new chats and behind 300 tokens
//   time    with the Neural Engine: time in turns with the GPU alone, the last token's scores beside the GPU's, and how many products it did
//   rest    the same after REST seconds without work, 5. After 10 the shared memory is gone, too
//   divide  DIVIDE="300+300 512+88": the time of these divisions with the Neural Engine, beside the GPU alone as today. In turns
//   waits   every handover on its own: how long the GPU waits for the product, what it loses beside that, how fast a product starts, and whether the GPU gets slower beside the Neural Engine (then the same
//           with jobs that do nothing, whose scores mean nothing)
//   spoiled the time if the first product fails twice, so that the GPU calculates all of them, beside the GPU alone and the Neural Engine
//   memory  what a prompt of the last length takes: this process (now and its peak) and the whole Mac, behind two prompts and after 13 s. Run it once with CORE_MODELS and once without: the difference counts
//   faults  the Neural Engine's sums beside whole ones from the processor for one product of every layer, a product that fails once, one that fails twice, the prompt behind it, and a Mac short of memory (only the sign for it, not the shortage itself)
// CORE_MODELS: folder of the models, needed for all but `bits`. DRAFT=FILE: the draft reads along. WIDE: most tokens of a piece, 512. Ends with 1 if something is wrong; a distance above LIMIT counts as wrong, too.
#include "../../../metalport/gguf/core/engine.h"
#include "../../../metalport/gguf/core/lanes.h"
#include "../../../metalport/gguf/core/units.h"
#include <array>
#include <atomic>
#include <map>
#include <vector>
#define private public          // `faults` looks at the sums themselves, before they become results
#include "../../../metalport/gguf/core/qwen4/neural.h"
#undef private
#include "../../../metalport/gguf/core/qwen4_draft/writer.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>
#include <libproc.h>
#include <mach/mach.h>
#include <unistd.h>

using namespace core;
static const int TURNS = getenv("CORE_TURNS") ? atoi(getenv("CORE_TURNS")) : 3, WIDE = getenv("WIDE") ? atoi(getenv("WIDE")) : 512;
static const double REST = getenv("REST") ? atof(getenv("REST")) : 5;
constexpr double LIMIT = 0.2;           // only finds what is broken: a single place says little about rounding. t_prompt_loss measures that
constexpr int BEFORE = 300;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double distance(const std::vector<float> & is, const std::vector<float> & should) {      // KL
    const double a = *std::max_element(should.begin(), should.end()), b = *std::max_element(is.begin(), is.end());
    double as = 0, bs = 0, kl = 0;
    for (size_t i = 0; i < is.size(); ++i) { as += std::exp(should[i] - a); bs += std::exp(is[i] - b); }
    for (size_t i = 0; i < is.size(); ++i) { const double p = should[i] - a - std::log(as); kl += std::exp(p)*(p - (is[i] - b - std::log(bs))); }
    return std::isfinite(kl) ? kl : 1e9;
}
static size_t best(const std::vector<float> & v) { return size_t(std::max_element(v.begin(), v.end()) - v.begin()); }
static double middle(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size()/2]; }

static void memory(const char * when) {
    rusage_info_v4 r{};
    proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *) &r);
    vm_statistics64_data_t v{};
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &v, &n);
    const double page = double(vm_kernel_page_size)/1e6;
    // as Activity Monitor counts: the programs' own pages, what is wired, and what is compressed. Mapped files aside
    printf("memory: %-28s this process %7.0f MB, its peak %7.0f MB, the whole Mac %7.0f MB\n", when, double(r.ri_phys_footprint)/1e6, double(r.ri_lifetime_max_phys_footprint)/1e6,
        double(v.internal_page_count - v.purgeable_count + v.wire_count + v.compressor_page_count)*page);
}
enum How { TODAY, GPU, NEURAL, PART };  // TODAY: a piece at a time, each waited for. The others: two in turns. PART: with the Neural Engine, but the attention's q stays on the GPU
int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc >= 4, "usage: t_qwen4_long CORE_FOLDER MODEL.gguf TOKENS [LENGTH ...]");
    std::vector<int> lengths;
    for (int a = 4; a < argc; ++a) lengths.push_back(atoi(argv[a]));
    if (lengths.empty()) lengths = {600, 1060, 2000, 3900};
    const std::string parts = getenv("PARTS") ? getenv("PARTS") : "bits,time,rest,faults";
    const auto wanted = [&](const char * name) { return ("," + parts + ",").find(std::string(",") + name + ",") != std::string::npos; };
    std::ifstream f(argv[3]);
    const std::vector<int32_t> text((std::istream_iterator<int32_t>(f)), std::istream_iterator<int32_t>());
    const int longest = *std::max_element(lengths.begin(), lengths.end());
    need(int(text.size()) > longest + BEFORE + 1, "the text is too short");
    setenv("CORE_LONG", "17", 0);              // the models are only loaded for this
    setenv("CORE_PIECE", std::to_string(WIDEST).c_str(), 1);
    Engine engine({argv[1]});
    auto model = open_model(engine, argv[2], longest + BEFORE + 64, false);
    need(model->most >= WIDE, "this model takes no pieces of this size");
    model->most = WIDE;
    std::unique_ptr<qwen4_draft::Writer> writer;
    if (getenv("DRAFT")) writer = std::make_unique<qwen4_draft::Writer>(engine, *model, getenv("DRAFT"));
    const size_t words = size_t(model->vocabulary());
    for (const int32_t id : text) need(id >= 0 && size_t(id) < words, "no such token");
    qwen4::Neural * neural = qwen4::neural_of(*model);
    if (neural) neural->settle();
    const bool works = neural && neural->works();
    printf("%s, pieces of %d, %s the draft, the Neural Engine %s\n", engine.chip.device.name.UTF8String, WIDE, writer ? "with" : "without", works ? "works" : "is not used");
    if (works) { printf("models for"); for (const int rows : neural->all()) printf(" %d", rows); puts(" tokens"); }
    need(works || parts == "bits" || parts == "memory", "the Neural Engine's models are missing or don't work here");

    struct Read { double ms; std::vector<float> scores, next; std::vector<char> kept, draft; };
    // keep: also what the chat keeps, and the next token
    std::vector<qwen4::Segment> * segments = nullptr;
    const auto read = [&](How how, int before, int n, bool keep, const std::vector<int> & pieces = {}) { @autoreleasepool {
        Read r;
        auto chat = writer ? writer->chat() : model->chat();
        const auto some = [&](const int32_t * ids, int count) { return writer ? writer->read(*chat, ids, count) : model->read(*chat, ids, count); };
        model->together = Model::NEVER;
        if (before) some(text.data(), before);
        model->together = how == TODAY ? Model::NEVER : 1;
        qwen4::trial = {false, how == GPU, how == PART, WIDE, pieces, segments};
        const double from = now();
        const float * s = some(text.data() + before, n);
        r.ms = now() - from;
        r.scores.assign(s, s + words);
        need(chat->stored == before + n && chat->kept == 0, "the chat has another number of tokens");
        if (keep) {
            for (const auto & [at, bytes] : chat->memory()) r.kept.insert(r.kept.end(), at, at + bytes);
            if (writer) for (id<MTLResource> held : static_cast<qwen4_draft::Memory &>(*chat->extra).held) { id<MTLBuffer> b = (id<MTLBuffer>) held; if (b.contents) r.draft.insert(r.draft.end(), (const char *) b.contents, (const char *) b.contents + b.length); }
            model->together = Model::NEVER;
            const float * t = model->check({{chat.get(), text.data() + before + n, 1, false}});
            r.next.assign(t, t + words);
        }
        return r;
    } };
    const auto same = [](const auto & a, const auto & b) { return a.size() == b.size() && !a.empty() && !memcmp(a.data(), b.data(), a.size()*sizeof(a[0])); };
    const auto plain = [](int n) {                      // the pieces as today's way takes them
        std::vector<int> all;
        for (; n > 0; n -= WIDE) all.push_back(std::min(n, WIDE));
        need(all.back() > ROWS, "the last piece of this length is too short for this test");
        return all;
    };
    bool good = true;
    if (parts == "memory") {
        const int n = lengths.back();
        memory("with the model open");
        for (int i = 0; i < 2; ++i) printf("memory: %d tokens in %.1f ms\n", n, read(works ? NEURAL : TODAY, 0, n, false).ms), memory(i ? "behind the second prompt" : "behind the first prompt");
        sleep(13);
        memory("13 s later");
        return 0;
    }
    for (const How how : {TODAY, GPU, NEURAL}) if (how != NEURAL || works) read(how, 0, 1100, false);      // the kernels are ready, and the chip is awake

    if (wanted("bits")) for (const int before : {0, BEFORE}) for (const int n : lengths) {
        const auto pieces = plain(n);
        const auto today = read(TODAY, before, n, true), two = read(GPU, before, n, true, pieces), again = read(GPU, before, n, true, pieces);
        const bool all = same(today.scores, two.scores) && same(today.kept, two.kept) && same(today.next, two.next) && (!writer || same(today.draft, two.draft)) && same(two.scores, again.scores) && same(two.kept, again.kept);
        size_t off = 0;
        for (size_t i = 0; i < std::min(today.kept.size(), two.kept.size()); ++i) off += today.kept[i] != two.kept[i];
        printf("bits: %4d tokens behind %3d: %s   scores %s, kept %s (%zu of %zu bytes differ), next token %s, draft %s, twice the same %s   %.1f and %.1f ms\n", n, before, all ? "the same" : "NOT THE SAME",
            same(today.scores, two.scores) ? "same" : "OTHER", same(today.kept, two.kept) ? "same" : "OTHER", off, today.kept.size(), same(today.next, two.next) ? "same" : "OTHER",
            !writer ? "-" : same(today.draft, two.draft) ? "same" : "OTHER", same(two.scores, again.scores) && same(two.kept, again.kept) ? "yes" : "NO", today.ms, two.ms);
        good = good && all;
    }
    for (const bool rest : {false, true}) if (wanted(rest ? "rest" : "time")) for (const int n : lengths) {
        if (rest && n != lengths.front() && n != lengths.back()) continue;
        std::vector<double> ms[4];
        std::vector<float> scores[4];
        int products = 0, repeated = 0, replaced = 0;
        for (int turn = 0; turn < TURNS; ++turn) for (int k = 0; k < 4; ++k) {
            const How how = How(turn%2 ? 3 - k : k);
            if (rest && (how == GPU || how == PART)) continue;
            if (rest) usleep(useconds_t(1e6*REST));
            auto r = read(how, 0, n, false);
            ms[how].push_back(r.ms);
            if (scores[how].empty()) scores[how] = r.scores;
            else if (!same(scores[how], r.scores)) { printf("%d tokens: other bits than the first time, way %d\n", n, how); good = false; }
            if (how == NEURAL) { products += neural->products; repeated += neural->repeated; replaced += neural->replaced; }
        }
        const double far = distance(scores[NEURAL], scores[TODAY]);
        printf("%s: %4d tokens: GPU alone %8.1f ms", rest ? "after a rest" : "time", n, middle(ms[TODAY]));
        if (!rest) printf(" | two in turns on the GPU %8.1f, KL %.1e", middle(ms[GPU]), distance(scores[GPU], scores[TODAY]));
        if (!rest) printf(" | Neural Engine without the attention's q %8.1f, KL %.1e", middle(ms[PART]), distance(scores[PART], scores[TODAY]));
        printf(" | with the Neural Engine %8.1f ms (%.1f to %.1f), %+.1f%%, KL %.1e%s, %d products, %d repeated, %d replaced\n", middle(ms[NEURAL]), *std::min_element(ms[NEURAL].begin(), ms[NEURAL].end()),
            *std::max_element(ms[NEURAL].begin(), ms[NEURAL].end()), 100*(middle(ms[NEURAL])/middle(ms[TODAY]) - 1), far, best(scores[NEURAL]) == best(scores[TODAY]) ? "" : ", ANOTHER BEST WORD", products/TURNS, repeated, replaced);
        if (const size_t a = best(scores[TODAY]), b = best(scores[NEURAL]); a != b) {
            // a near tie? The distance of both words, in both ways, as scores and as shares
            const auto share = [](const std::vector<float> & v, size_t w) { double sum = 0; for (const float s : v) sum += std::exp(double(s) - v[w]); return 100/sum; };
            printf("  word %zu or %zu: GPU alone %+.3f (%.1f%% and %.1f%%), two in turns on the GPU %+.3f, Neural Engine %+.3f (%.1f%% and %.1f%%)\n", a, b, scores[TODAY][a] - scores[TODAY][b], share(scores[TODAY], a), share(scores[TODAY], b),
                scores[GPU].empty() ? 0.f : scores[GPU][a] - scores[GPU][b], scores[NEURAL][a] - scores[NEURAL][b], share(scores[NEURAL], a), share(scores[NEURAL], b));
        }
        if (far > LIMIT || (n > WIDE && !products)) good = false;
    }
    if (wanted("waits")) for (const int n : lengths) {
        struct Sum { std::vector<double> total, busy, held, lost, start, job, worst; } sums[2];
        int handovers = 0;
        // at most two pieces a call, and the times are those of the last call: so a division of the whole prompt
        const int count = std::max(2, (n + 2*WIDE - 1)/(2*WIDE)*2);
        std::vector<int> pieces;
        for (int i = 0; i < count; ++i) pieces.push_back(n*(i + 1)/count - n*i/count);
        for (int turn = 0; turn < 2*TURNS; ++turn) {
            auto & to = sums[turn%2];
            std::vector<qwen4::Segment> all;
            neural->idle = turn%2; segments = &all;
            to.total.push_back(read(NEURAL, 0, n, false, pieces).ms);
            neural->idle = false; segments = nullptr;
            double busy = 0, held = 0, lost = 0, start = 0, job = 0, worst = 0;
            handovers = 0;
            for (size_t i = 0; i < all.size(); ++i) {
                const auto & s = all[i];
                const double begins = s.waits ? std::max(s.from, s.job_to) : s.from, before = i ? all[i - 1].to : s.from, ready = s.waits ? std::max(before, s.job_to) : before;
                busy += s.to - begins;
                held += ready - before; lost += std::max(0., begins - ready); worst = std::max(worst, begins - ready);
                if (s.waits) { ++handovers; start += s.job_from - s.asked; job += s.job_to - s.job_from; }
            }
            need(handovers, "no product was handed over");
            to.busy.push_back(busy*1e3); to.held.push_back(held*1e3); to.lost.push_back(lost*1e3); to.worst.push_back(worst*1e3); to.start.push_back(start*1e3/handovers); to.job.push_back(job*1e3/handovers);
        }
        printf("waits: %4d tokens in %d pieces, %d products: %.1f ms. The GPU works %.1f ms (%.1f with an idle Neural Engine), waits %.1f ms for products, and loses %.1f ms between submissions, %.3f ms each product, at most %.3f."
            " A product starts %.3f ms after the GPU gave it and takes %.3f ms\n", n, count, handovers, middle(sums[0].total), middle(sums[0].busy), middle(sums[1].busy), middle(sums[0].held), middle(sums[0].lost),
            middle(sums[0].lost)/handovers, middle(sums[0].worst), middle(sums[0].start), middle(sums[0].job));
        // The same in calls of two pieces, as a program reads it: what is lost between the calls
        std::vector<double> total, busy, between;
        int calls = 0;
        for (int turn = 0; turn < TURNS; ++turn) {
            std::vector<qwen4::Segment> all;
            segments = &all;
            total.push_back(read(NEURAL, 0, n, false).ms);
            segments = nullptr;
            double works = 0, lost = 0;
            calls = 1;
            for (size_t i = 0; i < all.size(); ++i) {
                works += all[i].to - (all[i].waits ? std::max(all[i].from, all[i].job_to) : all[i].from);
                // a call's first piece begins without a product, and so does its second one
                if (i > 1 && !all[i].waits && !all[i + 1].waits) { lost += all[i].from - all[i - 1].to; ++calls; }
            }
            busy.push_back(works*1e3); between.push_back(lost*1e3);
        }
        printf("  in %d calls: %.1f ms, the GPU works %.1f ms and has nothing for %.1f ms between the calls\n", calls, middle(total), middle(busy), middle(between));
    }
    if (wanted("divide")) {
        std::map<int, std::vector<std::vector<int>>> all;
        std::stringstream list(getenv("DIVIDE") ? getenv("DIVIDE") : "300+300 512+88 320+280");
        for (std::string word; list >> word;) {
            std::stringstream parts(word);
            std::vector<int> v;
            int sum = 0;
            for (std::string one; std::getline(parts, one, '+');) { v.push_back(atoi(one.c_str())); sum += v.back(); }
            need(sum <= longest, "a division is longer than the lengths of this run");
            all[sum].push_back(v);
        }
        for (const auto & [n, list] : all) {
            std::vector<std::vector<double>> ms(list.size() + 1);
            for (int turn = 0; turn < TURNS; ++turn) for (size_t i = 0; i <= list.size(); ++i) { const size_t k = turn%2 ? list.size() - i : i; ms[k].push_back(k ? read(NEURAL, 0, n, false, list[k - 1]).ms : read(TODAY, 0, n, false).ms); }
            printf("divide: %4d tokens: GPU alone %8.1f ms\n", n, middle(ms[0]));
            for (size_t i = 0; i < list.size(); ++i) { std::string name; for (const int p : list[i]) name += (name.empty() ? "" : "+") + std::to_string(p); printf("  %-40s %8.1f ms  %+.1f%%\n", name.c_str(), middle(ms[i + 1]), 100*(middle(ms[i + 1])/middle(ms[0]) - 1)); }
        }
    }
    if (wanted("spoiled")) for (const int n : lengths) {
        std::vector<double> ms[3];
        for (int turn = 0; turn < TURNS; ++turn) {
            ms[0].push_back(read(TODAY, 0, n, false).ms); ms[1].push_back(read(NEURAL, 0, n, false).ms);
            neural->spoil = [](int, int) { return true; };
            ms[2].push_back(read(NEURAL, 0, n, false).ms);
            neural->spoil = nullptr;
            good = good && !neural->works();
            neural->rest.end();
        }
        printf("spoiled: %4d tokens: GPU alone %.1f ms, with the Neural Engine %.1f, if its first product fails %.1f\n", n, middle(ms[0]), middle(ms[1]), middle(ms[2]));
    }
    if (wanted("faults")) {
        const int n = lengths.back();
        // The same product once on the Neural Engine and once with the processor's whole sums (units.h), with the layer's weights and made-up inputs, some columns 20 times as large.
        // THE LIMIT, calculated from the formats and fixed before any result of this comparison was read (1 January 2027): a sum is a whole number below 2^25 (2,048 x 127 x 127), and comes times 2^-15 as FP16.
        // Both sides have the same INT8 inputs and weights, so the rounding to INT8 allows no difference at all. Rounding once to FP16, in whatever direction, moves a sum by less than one place, and the two results
        // are numbers of FP16: so they are equal or neighbours, one place apart (2^-10 of the value, or less). Below 2^-14, FP16's smallest normal number, a chip may take 0, so that much is always allowed.
        // More than that means another calculation, or more than one rounding, and isn't passed. The control: one row of the processor's sums gets those of the next row, and exactly that row has to be found.
        {
            const int rows = 975;
            id<MTLDevice> device = engine.chip.device;
            const auto shared = [&](size_t bytes) { return Span{[device newBufferWithLength:bytes options:MTLResourceStorageModeShared]}; };
            const Span x = shared(size_t(rows)*qwen4::Neural::INPUTS*2), check = shared(1024);
            std::mt19937 dice(7);
            std::normal_distribution<float> normal;
            for (size_t i = 0; i < size_t(rows)*qwen4::Neural::INPUTS; ++i) ((__fp16 *) x.buffer.contents)[i] = __fp16(normal(dice)*(i%qwen4::Neural::INPUTS%97 ? 1 : 20));
            const size_t wide = qwen4::Neural::OUTPUTS, values = size_t(2*rows)*wide;
            struct Found { size_t other = 0, wrong = 0, rows = 0, row = 0; double places = 0; };      // other: sums that differ. wrong: by more than allowed, in so many rows, the last of them `row`
            const auto compare = [&](const std::vector<__fp16> & unit, const __fp16 * cores) {
                Found f;
                for (size_t r = 0; r < size_t(2*rows); ++r) {
                    size_t wrong = 0;
                    for (size_t i = r*wide; i < (r + 1)*wide; ++i) {
                        const double a = double(unit[i]), b = double(cores[i]), d = std::abs(a - b), top = std::max(std::abs(a), std::abs(b));
                        if (d == 0) continue;
                        const double place = top > 0 ? std::exp2(std::floor(std::log2(top)) - 10) : 0;
                        ++f.other;
                        if (!(d <= std::max(place, std::exp2(-14)))) ++wrong;       // also what is not a number
                        f.places = std::isfinite(d) ? std::max(f.places, d/std::max(place, std::exp2(-14))) : INFINITY;
                    }
                    if (wrong) { f.wrong += wrong; ++f.rows; f.row = r; }
                }
                return f;
            };
            need(neural->begin({rows}), "no room for a product");
            id<MTLSharedEvent> gate = [device newSharedEvent];
            auto & set = neural->sets[0];
            int layers = 0, controls = 0;
            Found all;
            for (int layer = 0; layer < qwen4::LAYERS; ++layer) if (neural->weights[size_t(layer)]) {
                id<MTLCommandBuffer> b = [engine.queue commandBuffer];
                Encoder e; e.engine = &engine; e.check = check; e.rows = 1; e.enc = [b computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                neural->open(e, 0, layer, x, rows);
                [e.enc endEncoding]; [b commit]; [b waitUntilCompleted];
                need(!b.error, "the GPU failed");
                __fp16 * sums = (__fp16 *) set.sums.at(set.model->rows).base;
                std::vector<__fp16> unit;
                std::fill(sums, sums + values, __fp16(NAN));            // nothing left from before may count
                neural->start(0, gate, 0);
                neural->lane.finish();
                unit.assign(sums, sums + values);
                std::fill(sums, sums + values, __fp16(NAN));
                plain_product(qwen4::Neural::INPUTS, qwen4::Neural::OUTPUTS, 2*rows, (const int8_t *) set.codes.at(set.model->rows).base, (const int8_t *) set.weights.base, sums);
                const Found f = compare(unit, sums);
                all.other += f.other; all.wrong += f.wrong; all.rows += f.rows; all.places = std::max(all.places, f.places); ++layers;
                const size_t bad = size_t(layer*37 + 5)%size_t(2*rows - 1);
                memcpy(sums + bad*wide, sums + (bad + 1)*wide, wide*2);
                const Found c = compare(unit, sums);
                controls += c.rows == f.rows + 1 && c.wrong > f.wrong && (f.rows || c.row == bad);
            }
            const bool all_ran = neural->products == layers && !neural->repeated && !neural->replaced;
            neural->end();
            const bool fine = layers && all_ran && !all.wrong && controls == layers;
            printf("faults: the Neural Engine's sums beside whole ones, %d layers: %s: %zu of %zu differ, by at most %.2f of what one rounding allows, %zu by more, in %zu rows\n",
                layers, fine ? "fine" : "NOT GOOD", all.other, size_t(layers)*values, all.places, all.wrong, all.rows);
            printf("faults: the control, one wrong row in every layer: found in %d of %d\n", controls, layers);
            good = good && fine;
        }
        const auto right = read(NEURAL, 0, n, true), today = read(TODAY, 0, n, true);
        const auto check = [&](const char * what, const Read & r, const Read & should, int repeated, bool replaced) {
            const bool bits = same(r.scores, should.scores) && same(r.kept, should.kept) && same(r.next, should.next), fine = bits && neural->repeated == repeated && (neural->replaced > 0) == replaced;
            printf("faults: %s: %s, %s bits (%.1f ms, %d repeated, %d for the GPU, KL %.1e)\n", what, fine ? "fine" : "NOT GOOD", bits ? "the same" : same(r.scores, should.scores) ? "other, but the scores' are the same," : "other", r.ms, neural->repeated.load(), neural->replaced.load(), distance(r.scores, should.scores));
            good = good && fine;
        };
        neural->spoil = [](int product, int attempt) { return product == 7 && !attempt; };
        check("one product fails once", read(NEURAL, 0, n, true), right, 1, false);
        neural->spoil = nullptr;
        // Controls: if the GPU took both ways of every product, or neither, these comparisons have to see it
        for (const int wrong : {1, 2}) {
            neural->wrong = wrong;
            const auto r = read(NEURAL, 0, n, true);
            neural->wrong = 0;
            const bool seen = !same(r.scores, right.scores) && !same(r.kept, right.kept);
            printf("faults: the control, %s way%s of every product taken: %s (%.1f ms)\n", wrong == 1 ? "both" : "neither", wrong == 1 ? "s" : "", seen ? "seen" : "NOT SEEN", r.ms);
            good = good && seen;
        }
        // A product that fails twice goes to the GPU, and so do all behind it. The Neural Engine then rests, also for the next part of this prompt
        const auto fails = [&](int number) { neural->rest.end(); neural->spoil = [number](int product, int) { return product == number; }; auto r = read(NEURAL, 0, n, true); neural->spoil = nullptr; return r; };
        const auto off = [&](const char * what) { const bool is = !neural->works(); printf("faults: %s: the Neural Engine %s\n", what, is ? "isn't used any more" : "IS STILL USED"); good = good && is; };
        // The first one: then everything is the GPU's, with its bits. The counts are those of the first part, as the second one never began with the Neural Engine
        // A state has two places, and the one that isn't in use still has what was there before the last cut. So all that is kept can only be compared with the same cuts: 1,952 tokens in two pieces, and the rest as
        // the GPU alone takes it. What counts for the answer is the same with any cuts at multiples of 32
        need(n == 3900, "this part knows the cuts of 3,900 tokens only");
        const std::vector<int> cuts{992, 960, 1024, 924};
        const auto first_one = fails(0);
        check("the first product fails twice, beside the GPU alone with the same cuts", first_one, read(GPU, 0, n, true, cuts), 1, true);
        const bool scores = same(first_one.scores, today.scores), next = same(first_one.next, today.next);
        printf("faults: the same beside the GPU alone as it cuts itself: scores %s, next token %s\n", scores ? "the same" : "OTHER", next ? "the same" : "OTHER");
        good = good && scores && next;
        off("behind it");
        check("the prompt behind that one", read(NEURAL, 0, n, true, plain(n)), today, 1, true);
        // One in the middle: those in front of it are the Neural Engine's. No bits to compare with but its own, whenever the lane finds out
        const auto middle_one = fails(7);
        off("behind one in the middle");
        check("the same again", fails(7), middle_one, 1, true);
        printf("faults: one product in the middle moves the last token by KL %.1e. Not judged\n", distance(middle_one.scores, right.scores));
        neural->rest.end();
        // only for comparison, nothing is judged by it: how far other cuts alone move the last token, on the GPU
        printf("faults: on the GPU alone, other cuts move the last token by KL");
        for (const auto & cuts : std::vector<std::vector<int>>{{n/4, n/4, n/4, n - n/4*3}, {n/4 + 10, n/4 - 10, n/4 + 10, n - n/4*3 - 10}, {n/4 - 7, n/4 + 7, n/4 - 7, n - n/4*3 + 7}, {n/4 + 21, n/4 + 2, n/4 - 30, n - n/4*3 + 7}})
            printf(" %.1e", distance(read(GPU, 0, n, false, cuts).scores, today.scores));
        puts("");
        check("and then none", read(NEURAL, 0, n, true), right, 0, false);
        neural->keep = 1;
        read(NEURAL, 0, n, false);
        const size_t held = neural->bytes();
        usleep(2500000);
        printf("faults: shared memory %.0f MB behind a prompt, %.0f MB later\n", double(held)/1e6, double(neural->bytes())/1e6);
        good = good && held && !neural->bytes();
        neural->tight = true;
        check("memory is short: the GPU alone", read(NEURAL, 0, n, true, plain(n)), today, 0, false);
        good = good && !neural->bytes();
        neural->tight = false;
        check("and then it's there again", read(NEURAL, 0, n, true), right, 0, false);
    }
    puts(good ? "ALL GOOD" : "NOT GOOD");
    return good ? 0 : 1;
} }
