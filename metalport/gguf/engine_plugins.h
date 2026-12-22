// Single translation unit plugin registry. Only explicitly enabled, compiled-in
// plugins are available. A model file cannot supply executable plugin code.
#include "qwen4_mtp.h"

bool accepts_plugin(const std::string & name, const char * path) {
    if (name == "none") return false;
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
    if (name==Qwen4Mtp::name && llama_model_n_layer_nextn(model)==1)
        return std::make_unique<Qwen4Mtp>(target,model,params,gpu);
    return nullptr;
}
