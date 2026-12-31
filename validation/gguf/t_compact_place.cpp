// Lets llama.cpp's own programs load the weights that build_t_compact keeps in a smaller order, as MetalPort's worker does.
// Built as a library and added with DYLD_INSERT_LIBRARIES: it takes the place of llama_model_load_from_file.
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <dlfcn.h>

static llama_model * load(const char * path, llama_model_params params) {
    static llama_model_tensor_buft_override place[2] = {};
    const auto names = reinterpret_cast<const char * (*)(const char *)>(dlsym(RTLD_DEFAULT, "mp_compact_names"));
    const auto type = reinterpret_cast<ggml_backend_buffer_type_t (*)()>(dlsym(RTLD_DEFAULT, "mp_compact_type"));
    if (const char * pattern = names && type ? names(path) : nullptr) {
        place[0] = {pattern, type()};
        params.tensor_buft_overrides = place;
        std::fprintf(stderr, "MP_COMPACT place %s\n", pattern);
    }
    return llama_model_load_from_file(path, params);
}
__attribute__((used, section("__DATA,__interpose"))) static struct { const void * now, * before; } swap[] = {
    {(const void *) load, (const void *) llama_model_load_from_file}};
