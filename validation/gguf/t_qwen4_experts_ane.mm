// How fast is the Neural Engine with many small products in one call, as Qwen4's experts would need? Weights and inputs come with the call as INT8.
//   clang++ -std=c++17 -O2 -fobjc-arc -framework CoreML -framework CoreVideo -framework Foundation -framework Metal -framework MetalPerformanceShaders -framework QuartzCore t_qwen4_experts_ane.mm
//   PROGRAM FOLDER KIND EXPERTS TOKENS [RUNS]
// KIND  gate   gate and up of each expert, 2,048 columns by 1,024 rows
//       down   512 columns by 2,048 rows, with half inputs
//       whole  the whole expert: gate, up, SiLU, product and down, with a scale for each token and row given as half values
//   an s at the end cuts the experts apart inside the model instead of one product with three dimensions
#define main other_main
#include "t_muse_ane.mm"
#undef main

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 5) return 2;
    const std::string dir = argv[1]; std::string kind = argv[2]; const int64_t E = atoi(argv[3]), T = atoi(argv[4]); const int runs = argc > 5 ? atoi(argv[5]) : 60;
    const bool apart = kind.back() == 's'; if (apart) kind.pop_back();
    const int64_t D = 2048, H = 512; Program p;
    auto wide = [&](const std::string & n, const Shape & s, half step) { return p.op("dequantize", {{"input", named(n)}, {"scale", of(f16(step))}, {"zero_point", of(zero8())}}, F16, s); };
    auto times = [&](const std::string & a, const std::string & b, const Shape & s, std::string name = "") { return p.op("matmul", {{"x", named(a)}, {"y", named(b)}, {"transpose_x", of(yes(false))}, {"transpose_y", of(yes(true))}}, F16, s, name); };
    auto two = [&](const char * op, const std::string & a, const std::string & b, const Shape & s, std::string name = "") { return p.op(op, {{"x", named(a)}, {"y", named(b)}}, F16, s, name); };
    std::vector<std::pair<std::string, Shape>> in; Shape out; std::string spec; double products = 0;
    if (kind == "gate" || kind == "down") {
        const int64_t K = kind == "gate" ? D : H, M = kind == "gate" ? 2*H : D;
        in = {{"x", {E, T, K}}, {"w", {E, M, K}}}; out = {E, T, M}; products = double(E)*T*K*M;
        if (!apart) times(kind == "gate" ? wide("x", in[0].second, 1/32.f) : "x", wide("w", in[1].second, 1/1024.f), out, "y");
        else {
            Msg all;
            for (int e = 0; e < E; ++e) {
                auto cut = [&](const char * n, int64_t rows, bool bytes) { return p.op("slice_by_size", {{"x", named(n)}, {"begin", of(ints({e, 0, 0}))}, {"size", of(ints({1, int(rows), int(K)}))}}, bytes ? I8 : F16, {1, rows, K}); };
                const std::string a = cut("x", T, kind == "gate"), b = wide(cut("w", M, true), {1, M, K}, 1/1024.f);
                all.b(1, Msg().b(1, times(kind == "gate" ? wide(a, {1, T, K}, 1/32.f) : a, b, {1, T, M})));
            }
            p.op("concat", {{"values", all}, {"axis", of(ints({0}, true))}, {"interleave", of(yes(false))}}, F16, out, "y");
        }
        spec = p.model(in, out, true, kind == "gate");
    } else {        // w holds gate, up and down one after the other: 1,024 rows of 2,048, then the 2,048 rows of 512 in 512 lines
        in = {{"x", {E, T, D}}, {"w", {E, 3*H, D}}, {"a", {E, T, 1}}, {"g", {E, 1, H}}, {"u", {E, 1, H}}, {"b", {E, 1, D}}}; out = {E, T, D}; products = double(E)*T*D*H*3;
        auto rows = [&](int at, Shape s) { return p.op("slice_by_size", {{"x", named("w")}, {"begin", of(ints({0, at, 0}))}, {"size", of(ints({int(E), int(H), int(D)}))}}, I8, s); };
        const std::string x = wide("x", in[0].second, 1/32.f);
        auto half_of = [&](int at, const char * scale) { const std::string y = times(x, wide(rows(at, {E, H, D}), {E, H, D}, 1/1024.f), {E, T, H}); return two("mul", two("mul", y, "a", {E, T, H}), scale, {E, T, H}); };
        const std::string gate = half_of(0, "g"), up = half_of(H, "u"), open = p.op("silu", {{"x", named(gate)}}, F16, {E, T, H}), middle = two("mul", open, up, {E, T, H});
        const std::string down = wide(rows(2*H, {E, H, D}), {E, H, D}, 1/1024.f);       // columns first, so it needs no turning
        const std::string y = p.op("matmul", {{"x", named(middle)}, {"y", named(down)}, {"transpose_x", of(yes(false))}, {"transpose_y", of(yes(false))}}, F16, out);
        two("mul", y, "b", out, "y");
        spec = p.model(in, out, true, true);
    }
    Loaded m = load(p, spec, dir); if (!m.model) return 1;
    NSMutableDictionary * d = [NSMutableDictionary new]; NSError * e = nil;
    for (auto & i : in) {
        const bool bytes = i.first == "w" || (i.first == "x" && kind != "down"); MLMultiArray * a = surface(i.second, bytes); const int64_t n = i.second.back();
        lines(a, false, [&](size_t l, half * to) { for (int64_t j = 0; j < n; ++j) if (bytes) ((int8_t *) to)[j] = int8_t((l*31 + j*17)%255 - 127); else to[j] = half(1/64.f); });
        d[@(i.first.c_str())] = a;
    }
    MLMultiArray * y = surface(out); auto from = feed(d); auto to = into(y); std::vector<double> t;
    for (int i = 0; i < runs; ++i) @autoreleasepool { const double at = now(); if (![m.model predictionFromFeatures:from options:to error:&e]) { printf("does not run: %s\n", e.localizedDescription.UTF8String); return 1; } t.push_back(now() - at); }
    std::sort(t.begin(), t.end());
    printf("%-7s %3lld experts, %4lld tokens each: median %.2f ms, %.2f T products/s, on:%s\n", argv[2], E, T, t[runs/2]*1e3, products/t[runs/2]/1e12, m.devices.c_str());
} return 0; }
