// Compare complete attention tensors from isolated b13044 libraries.
// stdout contains raw FP32 data for byte comparison. Diagnostics go to stderr.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

static bool sustained = false;

static bool probe(ggml_backend_t gpu, int queries, int keys, int heads, int kv_heads,
                  int selected, int masks, int streams, bool interleaved = false, float cap = 0,
                  bool clustered = false, bool blocks = false, bool causal = false) {
    constexpr int dim = 256;
    auto * ctx = ggml_init({8 << 20, nullptr, true});
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, interleaved ? heads : queries,
                                 interleaved ? queries : heads, streams);
    auto * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, dim, interleaved ? kv_heads : keys,
                                 interleaved ? keys : kv_heads, streams);
    auto * v = ggml_dup_tensor(ctx, k);
    auto * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, keys, queries, masks, streams);
    auto view = [&](ggml_tensor * t) {
        return interleaved ? ggml_permute(ctx, t, 0, 2, 1, 3) : t;
    };
    auto * out = ggml_flash_attn_ext(ctx, view(q), view(k), view(v), mask, 1.0f/16, 0, cap);
    ggml_flash_attn_ext_set_n_kv_max(out, selected);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (!buf) return false;

    std::mt19937 rng(71);
    auto sample = [&]() { return float(int(rng() % 8193)-4096)/2048; };
    std::vector<float> values(ggml_nelements(q));
    std::generate(values.begin(), values.end(), sample);
    ggml_backend_tensor_set(q, values.data(), 0, ggml_nbytes(q));
    std::vector<ggml_fp16_t> half(ggml_nelements(k));
    for (auto * tensor : {k, v}) {
        std::generate(half.begin(), half.end(), [&]() { return ggml_fp32_to_fp16(sample()); });
        ggml_backend_tensor_set(tensor, half.data(), 0, ggml_nbytes(tensor));
    }
    half.assign(ggml_nelements(mask), ggml_fp32_to_fp16(-INFINITY));
    for (int row = 0; row < queries*masks*streams; ++row) {
        if (causal) {
            // A synthetic causal mask at the observed prompt dimensions.
            // Keep 128 recent keys and sample older positions without replacement.
            const int end = keys - queries + row + 1;
            const int recent = std::min(128, end);
            const auto zero = ggml_fp32_to_fp16(0.f);
            std::fill_n(half.data() + row*keys + end - recent, recent, zero);
            const int count = std::min(selected, end) - recent;
            std::vector<int> older(end - recent);
            std::iota(older.begin(), older.end(), 0);
            for (int i = 0; i < count; ++i) {
                std::swap(older[i], older[i + rng() % (older.size() - i)]);
                half[row*keys + older[i]] = zero;
            }
            continue;
        }
        if (blocks) {
            // Neighboring queries share four-key blocks. Vary the last
            // block and additive biases independently for every row.
            const int count = selected - row%13;
            for (int i = 0; i < count; ++i) {
                const int block = ((row/16)*17 + (i/4)*31) % (keys/4);
                half[row*keys + block*4 + i%4] = ggml_fp32_to_fp16(i%5 ? 0.f : -0.25f);
            }
            continue;
        }
        if (clustered) {
            // Empty rows, partial SIMD blocks, both signs of bias, and long
            // contiguous runs ending at the last key (overflow rescan).
            const int spans[] = {0, 1, 31, 32, 33, 127, 128, 129, selected - 1, selected};
            const int length = spans[row%10];
            for (int i = 0; i < length; ++i) {
                const float bias = i%7 == 0 ? -65504.0f : (i%2 ? -1.25f : 0.25f);
                half[row*keys + keys - 1 - i] = ggml_fp32_to_fp16(bias);
            }
            continue;
        }
        const int count = row % 7 == 0 ? 1 : (selected ? selected : keys) - row % 13;
        for (int i = 0; i < count; ++i) {
            half[row*keys + (row*7 + i*31) % keys] = ggml_fp32_to_fp16(sample());
        }
    }
    ggml_backend_tensor_set(mask, half.data(), 0, ggml_nbytes(mask));
    using clock = std::chrono::steady_clock;
    std::vector<double> times;
    const int warmup = sustained ? 4 : 1;
    const int samples = sustained ? 15 : 7;
    for (int i = 0; i < warmup + samples; ++i) {
        auto start = clock::now();
        if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) return false;
        ggml_backend_synchronize(gpu);
        if (i >= warmup) times.push_back(std::chrono::duration<double, std::milli>(clock::now()-start).count());
    }
    std::sort(times.begin(), times.end());
    fprintf(stderr, "probe %d %d %d %d %d %d %d interleaved %d cap %.1f median_ms %.4f\n", queries, keys,
            heads, kv_heads, selected, masks, streams, int(interleaved), cap, times[samples/2]);
    ggml_backend_tensor_get(out, values.data(), 0, ggml_nbytes(out));
    for (float x : values) if (!std::isfinite(x)) return false;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return fwrite(values.data(), sizeof(float), values.size(), stdout) == values.size();
}

int main(int argc, char ** argv) {
    const bool packed = argc == 2 && !strcmp(argv[1], "packed");
    const bool blocks = argc == 2 && !strcmp(argv[1], "blocks");
    const bool causal = argc == 2 && !strcmp(argv[1], "causal");
    if (causal && setenv("MP_TRACE_VERIFY", "1", 1)) return 1;
    sustained = causal || blocks || (argc == 2 && !strcmp(argv[1], "timing"));
    if (argc > 2 || (argc == 2 && !packed && !sustained && strcmp(argv[1], "extended"))) return 2;
    auto * gpu = ggml_backend_metal_init();
    if (!gpu) return 1;
    if (causal) {
        bool ok = true;
        for (int keys : {2048, 8192, 16384, 30720, 32768}) {
            const int queries = keys == 30720 ? 2044 : 2048;
            ok = ok && probe(gpu, queries, keys, 16, 2, 2051, 1, 1, true, 0, false, false, true);
        }
        ggml_backend_free(gpu);
        return ok && fflush(stdout) == 0 ? 0 : 1;
    }
    if (blocks) {
        bool ok = probe(gpu, 1025, 8192, 16, 2, 2051, 1, 1, true, 0, false, true)
               && probe(gpu, 512, 32768, 16, 2, 2048, 1, 1, false, 0, false, true)
               && probe(gpu, 2048, 16384, 16, 2, 2048, 1, 1, true, 0, false, true);
        ggml_backend_free(gpu);
        return ok && fflush(stdout) == 0 ? 0 : 1;
    }
    if (sustained) {
        bool ok = probe(gpu, 1024, 16384, 16, 2, 2051, 1, 1)
               && probe(gpu, 2048, 12288, 16, 2, 2048, 1, 1, true)
               && probe(gpu, 257, 2048, 32, 2, 1025, 1, 2)
               && probe(gpu, 512, 32768, 16, 2, 2048, 1, 1, true);
        ggml_backend_free(gpu);
        return ok && fflush(stdout) == 0 ? 0 : 1;
    }
    if (!gpu) return 1;
    bool ok = probe(gpu, 1024, 16384, 16, 2, 2051, 1, 1)
           && probe(gpu, 133, 4096, 8, 2, 781, 1, 2)
           && probe(gpu, 97, 1024, 12, 2, 127, 1, 1)
           && probe(gpu, 65, 512, 6, 2, 99, 1, 1)
           && probe(gpu, 39, 512, 8, 2, 256, 2, 1)
           && probe(gpu, 33, 512, 4, 1, 32, 1, 1, true)
           && probe(gpu, 513, 8192, 16, 2, 2051, 1, 1, true)
           && probe(gpu, 96, 1024, 8, 2, 0, 1, 1, true)
           && probe(gpu, 91, 1024, 8, 2, 323, 1, 1, true, 12)
           && probe(gpu, 4, 512, 8, 2, 254, 1, 1);
    if (ok && argc == 2) {
        // One, two and four SIMD groups, with both full and partial blocks.
        ok = probe(gpu, 33, 512, 8, 1, 32, 1, 1)
          && probe(gpu, 73, 1024, 16, 2, 95, 1, 2, true)
          && probe(gpu, 137, 1024, 16, 2, 640, 1, 1)
          && probe(gpu, 257, 2048, 32, 2, 1025, 1, 2)
          && probe(gpu, 127, 2048, 24, 2, 513, 1, 1, true)
          && probe(gpu, 2048, 12288, 16, 2, 2048, 1, 1, true);
    }
    if (ok && packed) {
        ok = probe(gpu, 512, 32768, 16, 2, 2048, 1, 1, true)
          && probe(gpu, 256, 65535, 8, 1, 1024, 1, 1, false, 0, true)
          && probe(gpu, 256, 65536, 8, 1, 1024, 1, 1, false, 0, true)
          && probe(gpu, 255, 4096, 16, 2, 1024, 1, 1, true)
          && probe(gpu, 256, 4096, 16, 2, 1023, 1, 1)
          && probe(gpu, 257, 16384, 8, 1, 4096, 1, 2, true, 0, true)
          && probe(gpu, 256, 4096, 16, 2, 1024, 2, 1)
          && probe(gpu, 256, 4096, 16, 2, 1024, 1, 1, true, 12);
    }
    ggml_backend_free(gpu);
    return ok && fflush(stdout) == 0 ? 0 : 1;
}
