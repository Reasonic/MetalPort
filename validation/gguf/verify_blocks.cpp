// b13044 target-only measurement. No learned proposer or approximate acceptance.
// Every cycle consumes one pending token, width-1 guesses, and returns a bonus.
#include "llama.h"
#include "ggml-cpu.h"
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <sys/resource.h>

#ifdef MP_DIRECT_MATH
extern "C" void mp_direct_math(int mask);
#endif

using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
static void require(bool ok, const char * error) {
    if (!ok) throw std::runtime_error(error);
}

struct Probe {
    llama_context * ctx;
    llama_batch_ext * batch;
    int vocab;
    std::vector<llama_token> & ids;
    int prompt, count;
    int watch = 0;
    bool clean_split = false;
    std::vector<int> ends;
    CC_SHA256_CTX scores{};

    // Host-only digests at matched boundaries. Diagnostic runs include
    // serialization and must never be used for timing comparisons.
    void checkpoint(int consumed) {
        const auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        size_t bytes = llama_state_seq_get_size_ext(ctx,0,flags);
        require(bytes > 0 && bytes < (size_t(1)<<30), "invalid partial state size");
        std::vector<uint8_t> data(bytes);
        require(llama_state_seq_get_data_ext(ctx,data.data(),bytes,0,flags) == bytes,
                "incomplete partial state");
        unsigned char hash[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(data.data(), static_cast<CC_LONG>(bytes),hash);
        std::cerr << "MP_STATE " << consumed << " " << bytes << " ";
        for (auto byte : hash) std::cerr << std::hex << std::setfill('0') << std::setw(2) << int(byte);
        std::cerr << std::dec << std::endl;
    }

    void submit(int start, int n, bool prefill, int corrupt = -1) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) {
            llama_pos pos = start+i;
            auto token = ids[pos];
            if (i == corrupt) token = (token+1)%vocab;
            const int idx = llama_batch_ext_add_token(batch, 0, token);
            require(idx == i && llama_batch_ext_set_pos(batch, idx, &pos) &&
                    llama_batch_ext_set_output_logits(batch, idx, !prefill || pos == prompt-1),
                    "invalid batch");
        }
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "target decode failed");
    }

    // Check every logit. Keep the winning margin for the first divergent decision.
    int choose(int row, float & margin) {
        auto logits = llama_get_logits_ith(ctx, row);
        require(logits != nullptr, "missing logits");
        if (watch) CC_SHA256_Update(&scores,logits,static_cast<CC_LONG>(sizeof(float)*vocab));
        int best = -1;
        float first = -INFINITY, second = -INFINITY;
        for (int i = 0; i < vocab; ++i) {
            float v = logits[i];
            if (v > first) { second = first; first = v; best = i; }
            else if (v > second) second = v;
            else if (std::isnan(v)) throw std::runtime_error("NaN logit");
        }
        require(best >= 0 && std::isfinite(first) && std::isfinite(second), "invalid logits");
        margin = first-second;
        return best;
    }

    void run(int width, bool reject) {
        if (watch) CC_SHA256_Init(&scores);
#ifdef MP_DIRECT_MATH
        require(std::getenv("MP_DIRECT_MASK") != nullptr, "diagnostic mask required");
        const int mask = std::stoi(std::getenv("MP_DIRECT_MASK"));
        require(mask >= 0 && mask < 32, "invalid direct projection mask");
        mp_direct_math(0);
#endif
        auto mem = llama_get_memory(ctx);
        llama_memory_clear(mem, true);
        const auto start = Clock::now();
        int previous = 0;
        for (int end : ends) {
            submit(previous, end-previous, true);
            previous = end;
        }
        llama_synchronize(ctx);
        float gap = 0;
        int first = choose(-1,gap);
        require(first == ids[prompt], "prefill disagreed with direct answer");
        if (watch) checkpoint(0);
#ifdef MP_DIRECT_MATH
        mp_direct_math(mask);
#endif
        const auto decode = Clock::now();
        int consumed = 0, cycles = 0, forced = 0, mismatch = 0;
        double dispatch = 0, sync = 0, select = 0, commit = 0;
        float mismatch_gap = 0;
        while (consumed < count-1) {
            const int n = std::min(width, count-1-consumed);
            // Reject guesses 1..width-1 in successive cycles. Each rejection
            // leaves its correct replacement pending for the next cycle.
            const int bad = reject && forced+1 < width && n == width ? forced+1 : -1;
            const int keep = bad > 0 ? bad : n;
            const int pos = prompt+consumed;
            auto t = Clock::now();
            submit(pos,clean_split ? keep : n,false,clean_split ? -1 : bad);
            dispatch += elapsed(t);
            t = Clock::now();
            llama_synchronize(ctx);
            sync += elapsed(t);
            t = Clock::now();
            for (int i = 0; i < keep; ++i) {
                int predicted = choose(i,gap);
                const int step = consumed+i+2;
                if (watch && (std::abs(step-watch) <= 1 || (predicted != ids[pos+1+i] && !mismatch))) {
                    const auto * scores = llama_get_logits_ith(ctx,i);
                    std::cerr << "MP_DECISION " << step << " " << i << " " << std::setprecision(9)
                              << scores[predicted] << " " << scores[ids[pos+1+i]] << " " << gap
                              << " " << int(predicted == ids[pos+1+i]) << std::endl;
                }
                if (predicted != ids[pos+1+i] && mismatch == 0) {
                    // Continue teacher forcing for diagnostics. A single mismatch
                    // invalidates this entire run as a generation speed claim.
                    mismatch = consumed+i+2;
                    mismatch_gap = gap;
                }
            }
            select += elapsed(t);
            t = Clock::now();
            if (bad > 0) {
                if (!clean_split) require(llama_memory_seq_rm(mem,0,pos+keep,-1), "rollback unsupported");
                ++forced;
            }
            consumed += keep;
            require(llama_memory_seq_pos_max(mem,0) == prompt+consumed-1, "wrong committed position");
            ++cycles;
            if (watch && (bad > 0 || consumed == count-1)) checkpoint(consumed);
            commit += elapsed(t);
        }
        const double ms = elapsed(decode);
        require(!reject || forced == width-1, "incomplete rejection coverage");
        if (watch) {
            unsigned char hash[CC_SHA256_DIGEST_LENGTH];
            CC_SHA256_Final(hash,&scores);
            std::cerr << "MP_LOGITS " << count << " " << vocab << " ";
            for (auto byte : hash) std::cerr << std::hex << std::setfill('0') << std::setw(2) << int(byte);
            std::cerr << std::dec << std::endl;
        }
        struct rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        std::cout << "{\"width\":" << width << ",\"forced\":" << forced
#ifdef MP_DIRECT_MATH
            << ",\"direct_mask\":" << mask
#endif
            << ",\"audit_token\":" << watch << ",\"clean_split\":" << int(clean_split)
            << ",\"prompt_ends\":[";
        for (size_t i=0; i<ends.size(); ++i) std::cout << (i ? "," : "") << ends[i];
        std::cout << "]"
            << ",\"post_first\":" << consumed << ",\"cycles\":" << cycles
            << ",\"first_mismatch_1based\":" << mismatch << ",\"winner_margin\":" << mismatch_gap
            << ",\"prompt_ms\":" << std::chrono::duration<double,std::milli>(decode-start).count()
            << ",\"dispatch_ms\":" << dispatch << ",\"sync_ms\":" << sync
            << ",\"select_ms\":" << select << ",\"commit_ms\":" << commit
            << ",\"peak_rss_bytes\":" << usage.ru_maxrss
            << ",\"decode_ms\":" << ms << "}" << std::endl;
    }
};

int main(int argc, char ** argv) try {
    require(argc >= 4, "usage: verify_blocks model.gguf ids.txt widths... (negative forces rejection)");
    std::ifstream file(argv[2]);
    int prompt, count;
    require((file >> prompt >> count) && prompt > 0 && prompt <= 131072 &&
            count >= 2 && count <= 2048, "bad fixture lengths");
    std::vector<llama_token> ids(prompt+count);
    for (auto & id : ids) require(bool(file >> id), "short fixture");
    require((file >> std::ws).eof(), "trailing fixture data");
    std::ifstream splits(std::string(argv[2]) + ".ends");
    std::vector<int> ends;
    for (int end; splits >> end;) {
        const int previous = ends.empty() ? 0 : ends.back();
        require(end > previous && end <= prompt && end-previous <= 4096, "invalid prompt boundary");
        ends.push_back(end);
    }
    require(splits.eof() && !ends.empty() && ends.back()==prompt, "missing server boundaries");
    int max_width = 1;
    std::vector<int> widths;
    for (int i = 3; i < argc; ++i) {
        int w = std::stoi(argv[i]);
        require(w >= -8 && w <= 8 && w != 0 && w != -1, "invalid width");
        widths.push_back(w);
        max_width = std::max(max_width,std::abs(w));
    }
    llama_backend_init();
    llama_model_tensor_buft_override overrides[] = {
        {"per_layer_token_embd",ggml_backend_cpu_buffer_type()}, {nullptr,nullptr}};
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.tensor_buft_overrides = overrides;
    auto * model = llama_model_load_from_file(argv[1],mp);
    require(model, "model failed to load");
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (auto id : ids) require(id >= 0 && id < vocab, "invalid token");
    auto cp = llama_context_default_params();
    cp.n_ctx = prompt+2048;
    cp.n_batch = 4096;
    cp.n_ubatch = 2048;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.n_rs_seq = max_width-1;
    cp.kv_unified = false;
    auto * ctx = llama_init_from_model(model,cp);
    require(ctx, "context failed");
    auto * batch = llama_batch_ext_init(ctx);
    require(batch, "batch allocation failed");
    Probe probe{ctx,batch,vocab,ids,prompt,count};
    probe.ends = ends;
    if (const char * value = std::getenv("MP_AUDIT_TOKEN")) {
        probe.watch = std::stoi(value);
        require(probe.watch >= 2 && probe.watch <= count, "invalid audit position");
    }
    probe.clean_split = std::getenv("MP_CLEAN_SPLIT") != nullptr;
    require(!probe.clean_split || probe.watch, "clean split is diagnostic only");
    for (int width : widths) probe.run(std::abs(width),width<0);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
