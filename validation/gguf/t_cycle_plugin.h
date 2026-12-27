// Draft, check and replay as one stream of GPU work. Included by engine.cpp before qwen4_mtp.h.
//
// Old cycle: draft, wait, draft, wait, draft, wait, check, wait, choose, replay kept tokens, wait.
// New cycle: draft x depth without waiting (the GPU picks each token and hands it on), wait, check
// and replay of the whole block together, wait for the check only, choose, drop rejected rows.
// The target still sees the same tokens in the same graphs, and the CPU still picks every
// output token from the target's scores. Only drafts can differ, never output.
//
// Prompt: the draft head reads the target's hidden rows (134 MB per 4,096 tokens) from a GPU buffer
// that llama.cpp keeps for this, instead of a copy through host memory.
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include <time.h>
extern const std::vector<std::pair<std::string, ggml_tensor *>> &
    llama_internal_get_tensor_map(const llama_model *);

// ---- below: inside the worker's namespace ----
struct Chain {
    struct Api {
        bool (*setup)(ggml_backend_t, const ggml_tensor *, size_t);
        void (*hold)(bool); void (*grab)(bool); void (*choose)(int); void (*feed)(int, int); void (*follow)(int, int);
        void (*flush)(void); const int32_t * (*tokens)(void); const float * (*scores)(void); const float * (*states)(void); void (*drain)(void);
    };
    const Api * api = nullptr;
    ggml_backend_ptr backend;
    bool drafts = false, replay = false, prompt = false, trace = false;
    std::vector<double> marks;

    void init(const llama_model * model, size_t dim) {
        const char * parts = std::getenv("T_CYCLE");   // d drafts, r replay, p prompt rows; unset means all
        const std::string on = parts ? parts : "drp";
        prompt = on.find('p') != std::string::npos;   // library calls only, works with any Metal build
        trace = std::getenv("T_CYCLE_TRACE") != nullptr;
        auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!dev) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
        if (!dev) return;
        using Get = const void * (*)();
        auto get = (Get) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "mp_chain_api");
        if (!get) return;   // an ordinary Metal library: keep the old cycle
        const ggml_tensor * weight = nullptr;
        for (const auto & entry : llama_internal_get_tensor_map(model)) if (entry.first == "token_embd.weight") weight = entry.second;
        backend.reset(ggml_backend_dev_init(dev, nullptr));
        api = (const Api *) get();
        if (!backend || !api->setup(backend.get(), weight, dim*sizeof(float))) { api = nullptr; return; }
        drafts = on.find('d') != std::string::npos;
        replay = on.find('r') != std::string::npos;
    }
    void mark() { if (trace) marks.push_back(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-6); }
    void line() {
        if (!trace) return;
        std::fprintf(stderr, "MPTRACE CPU");
        for (double t : marks) std::fprintf(stderr, " %.4f", t);
        std::fprintf(stderr, "\n");
        marks.clear();
    }
};
// Leaves hold and grab off however the scope ends.
struct ChainScope {
    void (*set)(bool);
    ChainScope(void (*f)(bool)) : set(f) { set(true); }
    ~ChainScope() { set(false); }
};
