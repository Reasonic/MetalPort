// A real prompt in uneven pieces: last scores of every piece against the exact build, twice, and Metal's memory.
// t_profile_pieces MODEL IDS_FILE save|compare FILE PIECE...
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "llama.h"
#include <mach/mach.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
static double held() { return MTLCreateSystemDefaultDevice().currentAllocatedSize/1e6; }
static double process() {
    task_vm_info_data_t info; mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    return task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &info, &n) == KERN_SUCCESS ? info.phys_footprint/1e6 : -1;
}
int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 6) return 2;
    const bool save = !strcmp(argv[3], "save");
    FILE * file = fopen(argv[4], save ? "wb" : "rb");
    std::vector<int> pieces; int total = 0, most = 0;
    for (int i = 5; i < argc; ++i) { pieces.push_back(atoi(argv[i])); total += pieces.back(); most = std::max(most, pieces.back()); }
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    auto * model = llama_model_load_from_file(argv[1], mp);
    std::ifstream in(argv[2]); int n = 0, skip = 0; in >> n >> skip;
    std::vector<llama_token> ids(n); for (auto & id : ids) in >> id;
    if (!model || !file || total > n) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = total + 64; cp.n_batch = cp.n_ubatch = most; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.n_rs_seq = 7;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const double before = held();
    std::vector<std::vector<float>> first;
    bool steady = true;
    for (int pass = 0; pass < 2; ++pass) {
        llama_memory_clear(llama_get_memory(ctx), true);
        int at = 0;
        for (size_t i = 0; i < pieces.size(); at += pieces[i++]) {
            if (llama_decode(ctx, llama_batch_get_one(ids.data() + at, pieces[i]))) { printf("piece %d failed\n", pieces[i]); return 1; }
            const float * p = llama_get_logits_ith(ctx, -1);
            std::vector<float> got(p, p + vocab);
            if (pass) { steady = steady && !memcmp(got.data(), first[i].data(), 4*size_t(vocab)); continue; }
            first.push_back(got);
            size_t odd = 0; for (float f : got) odd += !std::isfinite(f);
            if (save) { fwrite(got.data(), 4, vocab, file); if (odd) printf("%d: not finite %zu\n", pieces[i], odd); continue; }
            std::vector<float> ref(vocab);
            if (fread(ref.data(), 4, vocab, file) != size_t(vocab)) return 1;
            auto sum = [](const std::vector<float> & x) { const double m = *std::max_element(x.begin(), x.end()); double s = 0; for (float f : x) s += std::exp(f - m); return m + std::log(s); };
            const double a = sum(ref), b = sum(got); double kl = 0;
            for (int j = 0; j < vocab; ++j) kl += std::exp(ref[j] - a)*((ref[j] - a) - (got[j] - b));
            const auto top = [](const std::vector<float> & x) { return int(std::max_element(x.begin(), x.end()) - x.begin()); };
            printf("  %5d tokens at %6d: KL %.5f same best %d not finite %zu%s\n", pieces[i], at, kl, top(ref) == top(got), odd, !memcmp(ref.data(), got.data(), 4*size_t(vocab)) ? " identical" : "");
        }
    }
    printf("second pass %s | Metal holds %.1f MB, %.1f before the prompt | process %.1f MB\n", steady ? "identical" : "DIFFERS", held(), before, process());
    fclose(file); llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
} }
