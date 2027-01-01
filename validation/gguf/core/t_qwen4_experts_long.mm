// t_qwen4_experts_long CORE_FOLDER MODEL.gguf TOKENS [ROWS,ROWS... [FORM ...]]: Qwen4's experts for a piece of a prompt (qwen4/experts_long.mm) against the plain way, on the real inputs of every layer that MODEL has (a file
// of the first 4 layers is enough). TOKENS: a file of t_core_values (.tokens).
// The text is read in sets of 16 rows with the plain way, and each layer's inputs, outputs and choices are kept. Then each number of rows goes through the long way alone: every row's output is compared, and the
// same piece has to give the same bits again. Times: all layers in one submission, in turns with today's way in sets of 16 rows. LONG_STEPS=1: also the time of every step.
// FORM ...: forms of the way in turns, NAME=TILES,GLU,DOWN,INPUTS,WHOLE,BESIDE as in experts_long.h. A form whose name ends with = before the numbers has to give the first form's bits, as in "beside==30,8,32,64,0,1".
// LONG_WHY=1: what down takes without one part of its work.
// Ends with 1 if a row is further from the plain one than the way allows, if a piece gives other bits the second time, or if an expert is missing.
#include "../../../metalport/gguf/core/model.h"
#include "../../../metalport/gguf/core/qwen4.h"
#include "../../../metalport/gguf/core/engine.h"
#include "../../../metalport/gguf/core/qwen4/experts_long.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <unistd.h>

using namespace core;
constexpr int MOST = WIDEST, W = qwen4::WIDTH, C = qwen4::CHOSEN;
struct Caught { const core::Layer * layer = nullptr; Span in, out, chosen; };
static std::map<int, Caught> caught;
static Engine * the_engine;
static const Way * way(const char * name) { for (const auto & w : ways()) if (!strcmp(w.name, name)) return &w; fail("there is no way %s", name); }
static const char * const KERNEL = R"(
kernel void t_long_copy(device const uint * from [[buffer(1)]], device uint * to [[buffer(2)]], constant uint & n [[buffer(30)]], uint i [[thread_position_in_grid]]) { if (i < n) to[i] = from[i]; }
)";
static void copy(Encoder & e, Span from, Span to, int n) { e.step("copy", "t_long_copy", {from, to}, MTLSizeMake(size_t(n + 255)/256, 1, 1), MTLSizeMake(256, 1, 1), uint32_t(n)); }
// The plain way, which also keeps what goes in and out
static const Register catcher{{"qwen4.experts", "qwen4.experts.caught", false, 1, ROWS, false, {}, {"t_long_copy"}, [](const Chip &, const core::Layer &) { return true; },
    [](Encoder & e, const core::Layer & l, const core::Places & places, int rows) {
        const auto & p = static_cast<const qwen4::Places &>(places);
        auto & c = caught[l.number];
        if (!c.layer) c = {&l, {the_engine->room(size_t(MOST)*W*4)}, {the_engine->room(size_t(MOST)*W*4)}, {the_engine->room(size_t(MOST)*C*4)}};
        const size_t at = size_t(p.guests[0].tokens - rows);        // tokens: with these rows
        if (at + size_t(rows) > MOST) return way("qwen4.experts.plain")->encode(e, l, places, rows);           // kernels are also prepared for chats that don't exist
        copy(e, p.input, c.in + at*W*4, rows*W);
        way("qwen4.experts.plain")->encode(e, l, places, rows);
        e.wait();
        copy(e, p.owed, c.out + at*W*4, rows*W); copy(e, p.chosen, c.chosen + at*C*4, rows*C);
    }, 1}};

template<class T> static T * of(const Span & s) { return (T *) ((char *) s.buffer.contents + s.at); }
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size()/2]; }

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 4) fail("usage: CORE_FOLDER MODEL.gguf TOKENS [ROWS,ROWS...]");
    setenv("CORE_ONLY", "qwen4.experts.caught,qwen4.experts.plain", 1);
    const std::string own = std::string(NSTemporaryDirectory().UTF8String) + "t_long." + std::to_string(getpid());
    [NSFileManager.defaultManager createDirectoryAtPath:@(own.c_str()) withIntermediateDirectories:YES attributes:nil error:nil];
    std::ofstream(own + "/t_long.metal") << KERNEL;
    // down with one part of its work left out: the same file with other names, changed as text
    std::vector<std::pair<std::string, std::vector<std::pair<std::string, std::string>>>> parts;
    if (getenv("LONG_WHY")) {
        const std::pair<std::string, std::string> add{"FOR_UNROLL (short s = 0; s < PARTS; ++s) v += part[set*PARTS + s][place];", "v = part[set*PARTS][place];"},
            keep{"FOR_UNROLL (short t = 0; t < T; ++t) FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) part[sg][(r*T + t)*64 + 2*lane + e] = acc[t][r][e];",
                "if (!mine) { FOR_UNROLL (short t = 0; t < T; ++t) FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) part[sg][(r*T + t)*64 + 2*lane + e] = acc[t][r][e]; }"},
            open{"const half4 low = as_type<half4>(a | 0x6400) - 1032.0h, high = as_type<half4>(b | 0x6400) - 1032.0h;", "const half4 low = as_type<half4>(q), high = as_type<half4>(q.yx);"},
            scale{"acc[t][r][e] += fma(by, m[r].thread_elements()[e], under*of[h][r][e]);", "acc[t][r][e] += m[r].thread_elements()[e];"},
            weights{"weights + ulong(k.expert)*(2048*288) + ((g.x*P + set)*8*T + fm)*288;", "weights + (set*8*T + fm)*288;"},
            inputs{"slot[r][e] = k.at + min(uint(8*r + fn + e), k.n - 1);", "slot[r][e] = min(uint(8*r + fn + e), k.n - 1);"};
        parts = {{"as_it_is", {}}, {"no_adding_up", {add, keep}}, {"codes_not_opened", {open}}, {"no_scales_and_sums", {scale}}, {"weights_from_the_cache", {weights}}, {"inputs_from_the_cache", {inputs}}, {"products_only", {add, keep, open, scale, weights, inputs}}};
        std::ifstream f(std::string(argv[1]) + "/qwen4/experts_long.metal");
        const std::string text((std::istreambuf_iterator<char>(f)), {});
        need(!text.empty(), "the experts' kernels are missing");
        for (const auto & [name, changes] : parts) {
            std::string t = text;
            for (const auto & [from, to] : changes) { const size_t at = t.find(from); if (at == t.npos || t.find(from, at + 1) != t.npos) fail("down has changed, so this test can't leave out: %s", name.c_str()); t.replace(at, from.size(), to); }
            for (size_t at = 0; (at = t.find("experts_long_", at)) != t.npos;) t.replace(at, 13, "t_" + name + "_");
            std::ofstream(own + "/t_" + name + ".metal") << t;
        }
    }
    Engine engine({argv[1], own});
    the_engine = &engine;
    std::vector<int32_t> tokens;
    { std::ifstream f(argv[3], std::ios::binary | std::ios::ate); need(bool(f), "the file of tokens is missing"); tokens.resize(size_t(f.tellg())/4); f.seekg(0); f.read((char *) tokens.data(), std::streamsize(tokens.size()*4)); }
    const int32_t * text = tokens.data() + 2 + tokens[1];
    need(tokens.size() >= size_t(2 + tokens[1] + MOST), "the text is too short");
    auto model = open_model(engine, argv[2], 2*MOST, false);
    model->watch = [](const char *, int, const float *, int) {};           // or the last layer would only see the rows whose scores are wanted
    auto chat = model->chat();
    model->read(*chat, text, MOST);
    need(!caught.empty() && chat->stored == MOST, "nothing was kept");
    const Way * lengthy = way("qwen4.experts.long"), * today = way("qwen4.experts.four");
    need(engine.has(*lengthy) && engine.has(*today), "a way has no kernels here");
    printf("%s, %zu layers, %d tokens\n", engine.chip.device.name.UTF8String, caught.size(), MOST);

    std::vector<int> sizes;
    if (argc > 4) for (const char * c = argv[4]; *c; c += *c == ',') sizes.push_back(int(strtol(c, (char **) &c, 10)));
    else sizes = {17, 32, 50, 64, 128, 190, 256, 512, 1024};
    struct Form { std::string name; qwen4::LongForm form; bool bits; };
    std::vector<Form> forms;
    for (int i = 5; i < argc; ++i) {
        const std::string a = argv[i]; const size_t at = a.find('=');
        need(at != a.npos, "a form is NAME=TILES,GLU,DOWN,INPUTS,WHOLE,BESIDE");
        const bool bits = a[at + 1] == '=';
        qwen4::LongForm f; int whole, beside;
        need(sscanf(a.c_str() + at + 1 + bits, "%d,%d,%d,%d,%d,%d", &f.tiles, &f.glu, &f.down, &f.inputs, &whole, &beside) == 6, "a form is NAME=TILES,GLU,DOWN,INPUTS,WHOLE,BESIDE");
        f.whole = whole; f.beside = beside;
        forms.push_back({a.substr(0, at), f, bits});
    }
    if (forms.empty()) forms = {{"long", qwen4::long_form, true}};
    std::map<int, Span> half;
    for (auto & [number, c] : caught) {
        need(lengthy->fits(engine.chip, *c.layer), "the long way doesn't fit this layer");
        half[number] = {engine.room(size_t(MOST)*W*2)};
        for (size_t i = 0; i < size_t(MOST)*W; ++i) of<__fp16>(half[number])[i] = __fp16(of<float>(c.in)[i]);
    }
    const Span scratch = {engine.room(128 << 20)}, out = {engine.room(size_t(MOST)*W*4*caught.size())}, chosen = {engine.room(size_t(MOST)*C*4*caught.size())}, checks = {engine.room(size_t(MOST/ROWS + 2)*2*sizeof(Check))};
    // one submission with all layers: the long way with n rows, or today's in sets of 16
    const auto run = [&](const Way & w, int n, const Caught * only = nullptr) { @autoreleasepool {
        id<MTLCommandBuffer> cb = [engine.queue commandBuffer];
        Encoder e; e.engine = &engine;
        if (!engine.trace) { e.enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; [e.enc waitForFence:engine.fence]; }
        const int set = &w == lengthy ? n : ROWS;
        size_t layer = 0;
        for (auto & [number, c] : caught) {
            if (only && only != &c) { ++layer; continue; }
            for (int from = 0, i = 0; from < n; from += set, ++i) {
                const int rows = std::min(set, n - from);
                auto * check = of<Check>(checks) + 2*i;
                check[0] = check[1] = Check{uint32_t(rows), uint32_t(from), uint32_t(from), 0, 0, 0, 0, 0};
                qwen4::Places p;
                p.scratch = scratch; p.chats = 1; p.guests[0] = {0, rows, from + rows, 0, false};
                p.input = c.in + size_t(from)*W*4; p.input16 = half[number] + size_t(from)*W*2; p.owed = out + (layer*MOST + size_t(from))*W*4; p.chosen = chosen + (layer*MOST + size_t(from))*C*4;
                e.checks = e.check = checks + size_t(2*i)*sizeof(Check);
                e.rows = rows; e.round = w.round; e.bound = false;
                w.encode(e, *c.layer, p, rows);
                e.wait();
            }
            ++layer;
        }
        if (engine.trace) return 0.0;
        [e.enc updateFence:engine.fence]; [e.enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) fail("%s", cb.error.localizedDescription.UTF8String);
        return (cb.GPUEndTime - cb.GPUStartTime)*1e6/double(caught.size());
    } };

    bool good = true;
    const size_t values = size_t(MOST)*W*caught.size();
    for (int n : sizes) {
        need(n > ROWS && n <= MOST, "a piece has 17 to 1,024 rows");
        engine.ready->touch();
        // every form's values against the plain way, and its bits against those of the first form
        std::vector<std::string> lines(forms.size());
        std::vector<std::vector<float>> first(forms.size());
        std::vector<bool> ok(forms.size());
        for (size_t f = 0; f < forms.size(); ++f) {
            qwen4::long_form = forms[f].form;
            std::fill(of<float>(out), of<float>(out) + values, NAN); std::fill(of<int32_t>(chosen), of<int32_t>(chosen) + size_t(MOST)*C*caught.size(), -1);
            run(*lengthy, n);
            first[f].assign(of<float>(out), of<float>(out) + values);
            double most = 0, sum = 0; int other = 0; size_t layer = 0;
            for (auto & [number, c] : caught) {
                for (int r = 0; r < n; ++r) {
                    const float * is = first[f].data() + (layer*MOST + size_t(r))*W, * should = of<float>(c.out) + size_t(r)*W;
                    double off = 0, all = 0;
                    for (int i = 0; i < W; ++i) { off += std::pow(double(is[i]) - should[i], 2); all += std::pow(double(should[i]), 2); }
                    const double far = std::sqrt(off/all);
                    const int32_t * x = of<int32_t>(chosen) + (layer*MOST + size_t(r))*C, * y = of<int32_t>(c.chosen) + size_t(r)*C;
                    std::vector<int32_t> a(x, x + C), b(y, y + C);
                    std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
                    if (a != b) { ++other; continue; }          // then the values have to differ
                    most = std::isfinite(far) ? std::max(most, far) : INFINITY; sum += far;
                }
                ++layer;
            }
            const int pairs = n*int(caught.size());
            // FP16 inputs can turn a choice between two experts that are nearly level, so a few rows may have other ones
            ok[f] = most <= lengthy->error && other <= pairs/50 + 1;
            char line[200]; snprintf(line, sizeof line, "%.1e, %.1e     %d of %d", most, sum/std::max(1, pairs - other), other, pairs);
            lines[f] = line;
        }
        // times in turns, each round begins with another form. The last one is today's way
        const size_t all = forms.size() + 1;
        std::vector<std::vector<double>> times(all);
        const int turns = forms.size() > 1 ? 13 : 18;
        for (int i = 0; i < turns; ++i) for (size_t k = 0; k < all; ++k) {
            const size_t f = (k + size_t(i))%all;
            if (f + 1 == all && forms.size() > 1) continue;
            if (f + 1 < all) qwen4::long_form = forms[f].form;
            const double t = run(f + 1 < all ? *lengthy : *today, n);
            if (i > 2) times[f].push_back(t);
        }
        if (n == sizes[0]) printf("rows  form                       us a layer: median, best   a row     furthest row, mean     rows with other experts   the same bits again   as the first form\n");
        for (size_t f = 0; f < forms.size(); ++f) {
            qwen4::long_form = forms[f].form;
            run(*lengthy, n);
            const auto same = [&](const float * with) { bool equal = true; for (size_t k = 0; k < caught.size(); ++k) equal &= !memcmp(first[f].data() + k*MOST*W, with + k*MOST*W, size_t(n)*W*4); return equal; };
            const bool again = same(of<float>(out)), as_first = same(first[0].data()), bits = as_first || !forms[f].bits;
            ok[f] = ok[f] && again && bits;
            good &= ok[f];
            printf("%4d  %-28s %8.0f %8.0f   %8.2f     %s     %s   %s%s\n", n, forms[f].name.c_str(), median(times[f]), *std::min_element(times[f].begin(), times[f].end()), median(times[f])/n, lines[f].c_str(), again ? "yes" : "NO", as_first ? "yes" : "no",
                ok[f] ? "" : "   WRONG");
        }
        if (!times.back().empty()) printf("%4d  %-28s %8.0f %8.0f   %8.2f\n", n, "today, in sets of 16", median(times.back()), *std::min_element(times.back().begin(), times.back().end()), median(times.back())/n);
    }
    if (getenv("LONG_STEPS")) {
        engine.trace = true;
        for (int n : sizes) for (const auto & f : forms) {
            qwen4::long_form = f.form;
            for (int i = 0; i < 2; ++i) run(*lengthy, n);
            engine.times.clear();
            for (int i = 0; i < 12; ++i) run(*lengthy, n);
            printf("%4d rows, %s, each step alone, us a layer:", n, f.name.c_str());
            for (const auto & [name, t] : engine.times) printf("  %s %.0f", name.c_str(), t.first*1e6/12/double(caught.size()));
            printf("\n");
        }
        engine.trace = false;
    }
    if (!parts.empty()) for (int n : {512, 1024}) {     // what down's tiles of 32 rows take with one part of the work left out. Their values mean nothing
        qwen4::long_form = {};
        const qwen4::LongPlaces at(scratch, n);
        std::map<std::string, std::vector<double>> us;
        double tiles = 0;
        for (auto & [number, c] : caught) {
            run(*lengthy, n, &c);                       // leaves its list and its values in between
            const uint32_t * groups = of<uint32_t>(at.list + 7*12);
            tiles += groups[1];
            for (int i = 0; i < 10; ++i) for (size_t k = 0; k < parts.size() + 1; ++k) @autoreleasepool {
                const size_t v = (k + size_t(i))%(parts.size() + 1);
                id<MTLCommandBuffer> cb = [engine.queue commandBuffer];
                Encoder e; e.engine = &engine;
                e.enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; [e.enc waitForFence:engine.fence];
                e.checks = e.check = checks; e.rows = n; e.round = lengthy->round; e.bound = false;
                const auto & l = *c.layer;
                if (v == parts.size()) e.step("glu", "experts_long_glu8_32", {l["ffn_gate_exps"].data, l["ffn_up_exps"].data, half[number], at.list, at.middle, at.sums}, at.list + 3*12, MTLSizeMake(256, 1, 1));
                else e.step("down", ("t_" + parts[v].first + "_down32_64_32").c_str(), {l["ffn_down_exps"].data, at.middle, at.sums, at.list, at.down}, at.list + 7*12, MTLSizeMake(256, 1, 1));
                [e.enc updateFence:engine.fence]; [e.enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.error) fail("%s", cb.error.localizedDescription.UTF8String);
                if (i) us[v == parts.size() ? "gate and up, tiles of 32" : parts[v].first].push_back((cb.GPUEndTime - cb.GPUStartTime)*1e6);
            }
        }
        const double layers = double(caught.size()), products = tiles*32*512*2048;
        printf("%d rows, %.0f tiles of 32 rows a layer, us a layer and trillion multiplications a second:\n", n, tiles/layers);
        const auto line = [&](const std::string & name, double twice) { const auto & v = us[name]; double sum = 0; for (size_t i = 0; i < v.size(); i += 9) sum += median({v.begin() + ptrdiff_t(i), v.begin() + ptrdiff_t(i) + 9}); printf("  %-26s %7.0f  %5.2f\n", name.c_str(), sum/layers, twice*products/sum/1e6); };
        for (const auto & p : parts) line(p.first, 1);
        line("gate and up, tiles of 32", 2);
    }
    printf("%s\n", good ? "good" : "NOT GOOD");
    return good ? 0 : 1;
} }
