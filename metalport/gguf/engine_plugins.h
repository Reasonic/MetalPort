// Single translation unit plugin registry. Only explicitly enabled, compiled-in
// plugins are available. A model file cannot supply executable plugin code.
#include "qwen4_mtp.h"
#if __has_include("dflash2.h")      // builds with their own source list may leave it out
#include "dflash2.h"
#define MP_SEPARATE_DRAFT
#endif

// The draft has its own GGUF, so the target file loads no draft layers.
bool separate_draft(const std::string & name) {
#ifdef MP_SEPARATE_DRAFT
    return name == DFlash2::name;
#else
    return false;
#endif
}

// How many tokens a check needs room for. A separate draft guesses no more than its own block.
int useful_depth(const std::string & name, int depth) {
#ifdef MP_SEPARATE_DRAFT
    if (separate_draft(name)) return draft_block_depth(depth);
#endif
    return depth;
}

// Whether the target file must load its own draft layers.
bool accepts_plugin(const std::string & name, const char * path) {
    if (name == "none" || separate_draft(name)) return false;
    check(name == Qwen4Mtp::name,"unknown plugin");
    std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
        gguf_init_from_file(path,{true,nullptr}),gguf_free);
    check(bool(header),"invalid GGUF");
    auto key=gguf_find_key(header.get(),"general.architecture");
    return key>=0 && gguf_get_kv_type(header.get(),key)==GGUF_TYPE_STRING &&
           Qwen4Mtp::supports(gguf_get_val_str(header.get(),key));
}

std::unique_ptr<ProposalSource> make_plugin(const std::string & name, Context & target,
        llama_model * model, llama_context_params params, bool gpu) {
#ifdef MP_SEPARATE_DRAFT
    if (separate_draft(name)) return std::make_unique<DFlash2>(target,params);
#endif
    if (name==Qwen4Mtp::name && llama_model_n_layer_nextn(model)==1)
        return std::make_unique<Qwen4Mtp>(target,model,params,gpu);
    return nullptr;
}
