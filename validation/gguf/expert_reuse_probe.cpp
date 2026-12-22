// Amortize the command-buffer wait across independent projections with disjoint
// weight banks. Digest every result, including zeroed experts and fallbacks.
#include "expert_inputs.h"
#include <string>
#include <cstdlib>
static bool swiglu = false;
static bool block = false;
static bool ordered = false;
static bool down_only = false;

static bool probe(ggml_backend_t gpu, int k, int m, int n, int top, int banks,
                  std::vector<std::string> patterns, bool expanded=false) {
    Trial t;
    const int stride = top+5;
    auto * weights = down_only ? nullptr : ggml_new_tensor_3d(t.ctx, GGML_TYPE_IQ4_XS, k, m, 32*banks);
    auto * second = swiglu && !down_only ? ggml_dup_tensor(t.ctx, weights) : nullptr;
    auto * input = ggml_new_tensor_3d(t.ctx, GGML_TYPE_F32, down_only ? m : k, expanded ? top : 1, n);
    auto * down = block ? ggml_new_tensor_3d(t.ctx, GGML_TYPE_Q4_K, m, k, 32*banks) : nullptr;
    auto * scales = block ? ggml_new_tensor_3d(t.ctx, GGML_TYPE_F32, 1, top, n) : nullptr;
    auto * graph = ggml_new_graph(t.ctx);
    std::vector<ggml_tensor *> routes, outputs;
    for (int i=0; i<banks; ++i) {
        auto * storage = ggml_new_tensor_2d(t.ctx, GGML_TYPE_I32, stride, n);
        auto * ids = ggml_view_2d(t.ctx, storage, top, n, storage->nb[1], sizeof(int32_t));
        auto * y = down_only ? input : ggml_mul_mat_id(t.ctx, weights, input, ids);
        if (swiglu && !down_only) {
            auto * up = ggml_mul_mat_id(t.ctx, second, input, ids);
            if (patterns.front()=="visible") ggml_set_output(y);
            y = patterns.front()=="geglu" ? ggml_geglu_split(t.ctx, y, up) : ggml_swiglu_split(t.ctx, y, up);
        }
        if (block) {
            if (patterns.front()=="exposed") ggml_set_output(y);
            auto * selected = patterns.front()=="separate" ?
                ggml_view_2d(t.ctx, storage, top, n, storage->nb[1], sizeof(int32_t)) : ids;
            auto * projected = ggml_mul_mat_id(t.ctx, down, y, selected);
            if (down_only) {
                y = projected;
            } else {
                auto * weighted = ggml_mul(t.ctx, projected, scales);
                std::vector<ggml_tensor *> slices;
                if (ordered) ggml_build_forward_expand(graph, weighted);
                for (int j=0; j<top; ++j) {
                    auto * slice = ggml_view_2d(t.ctx, weighted, k, n, weighted->nb[2], j*weighted->nb[1]);
                    if (ordered) ggml_build_forward_expand(graph, slice);
                    slices.push_back(slice);
                }
                y = slices.front();
                for (int j=1; j<top; ++j) y = ggml_add(t.ctx, y, slices[j]);
            }
        }
        ggml_set_output(y);
        ggml_build_forward_expand(graph, y);
        routes.push_back(storage);
        outputs.push_back(y);
    }
    t.buf = ggml_backend_alloc_ctx_tensors(t.ctx, gpu);
    if (!t.buf) return false;
    if (weights) fill_expert(t,weights);
    if (second) fill_expert(t,second);
    if (block) {
        fill_expert(t,down);
        t.fill(scales,0.12f,0.125f);
    }
    t.fill(input,1);
    for (const auto & pattern : patterns) {
        if (pattern=="fractional") t.fill(input,0.19737f,0.01455f);
        for (int bank=0; bank<banks; ++bank) {
            std::vector<int32_t> ids(stride*n, -1);
            // Four uses of one expert, two triples, four pairs and 14 singletons.
            const int mixed[] = {0,1,2,3,4,7,8,9, 0,1,2,5,6,10,11,12,
                                 0,1,3,5,13,14,15,16, 0,2,4,6,17,18,19,20};
            for (int i=0; i<n; ++i) {
                for (int j=0; j<top; ++j) {
                    int id = (i*top+j)%32;
                    if (pattern=="mixed" || pattern=="holes" || pattern=="fractional") id=mixed[id];
                    if (pattern=="shared") id=j;
                    if (pattern=="repeat") id=0;
                    if (pattern=="twice") id%=16;
                    if (pattern=="random") id=t.rng()%32;
                    ids[i*stride+j+1] = (pattern=="holes" && (i+j)%4==0) ? -1 :
                        bank*32+(id*13+bank)%32;
                }
                std::shuffle(ids.begin()+i*stride+1, ids.begin()+i*stride+1+top, t.rng);
            }
            ggml_backend_tensor_set(routes[bank],ids.data(),0,ggml_nbytes(routes[bank]));
        }
        // Collect dispatch diagnostics outside the timed interval.
        if (block) {
            if (setenv("MP_TRACE_VERIFY","1",1)) return false;
            if (ggml_backend_graph_compute(gpu,graph)!=GGML_STATUS_SUCCESS) return false;
            ggml_backend_synchronize(gpu);
            if (unsetenv("MP_TRACE_VERIFY")) return false;
        }
        using clock = std::chrono::steady_clock;
        std::vector<double> times;
        for (int i=0; i<49; ++i) {
            const auto start = clock::now();
            if (ggml_backend_graph_compute(gpu,graph)!=GGML_STATUS_SUCCESS) return false;
            ggml_backend_synchronize(gpu);
            if (i>=8) times.push_back(std::chrono::duration<double,std::milli>(clock::now()-start).count());
        }
        std::sort(times.begin(),times.end());
        std::vector<float> values(ggml_nelements(outputs.front())*banks);
        for (int i=0; i<banks; ++i) {
            ggml_backend_tensor_get(outputs[i], values.data()+size_t(i)*ggml_nelements(outputs[i]),0,ggml_nbytes(outputs[i]));
        }
        for (float v : values) if (!std::isfinite(v)) return false;
        unsigned char sha[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(values.data(), CC_LONG(values.size()*sizeof(float)), sha);
        printf("%s%s %zu %.6f ",down_only?"down_":"",pattern.c_str(),values.size(),times[times.size()/2]);
        for (auto byte : sha) printf("%02x",byte);
        printf("\n");
    }
    return true;
}

int main(int argc,char ** argv) {
    swiglu = argc==2 && !strcmp(argv[1],"swiglu");
    if (swiglu && setenv("MP_TRACE_VERIFY","1",1)) return 1;
    auto * gpu = ggml_backend_metal_init();
    if (!gpu) return 1;
    const bool joint = argc==2 && !strcmp(argv[1],"joint");
    ordered = joint || (argc==2 && !strcmp(argv[1],"ordered"));
    block = ordered || (argc==2 && !strcmp(argv[1],"block"));
    if (block) {
        swiglu = true;
        bool ok = probe(gpu,2048,512,4,8,6,{"mixed","distinct","shared","holes","fractional"})
               && probe(gpu,768,512,4,8,1,{"narrow"})
               && probe(gpu,2048,768,4,8,1,{"deep"})
               && probe(gpu,1024,512,4,4,1,{"top4"})
               && probe(gpu,1024,512,3,8,1,{"short"});
        if (joint) {
            ok = ok && probe(gpu,1024,512,4,8,1,{"random","repeat","twice"})
                    && probe(gpu,1024,512,4,8,1,{"exposed"})
                    && probe(gpu,1024,512,4,8,1,{"separate"});
        }
        down_only = true;
        ok = ok && probe(gpu,2048,512,4,8,6,{"mixed","shared","holes"},true);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    const bool ok = probe(gpu,2048,512,4,8,8,{"distinct","mixed","shared","twice","random","holes","repeat","fractional"})
        && probe(gpu,768,260,4,8,1,{"odd_depth"})
        && probe(gpu,256,64,4,8,1,{"short_depth"})
        && probe(gpu,512,258,4,8,1,{"tail"})
        && probe(gpu,512,256,4,8,1,{"expanded"},true)
        && probe(gpu,512,256,1,8,1,{"single"})
        && probe(gpu,512,256,4,4,1,{"top4"})
        && probe(gpu,512,256,8,8,1,{"long"})
        && (!swiglu || (probe(gpu,512,256,4,8,1,{"visible"})
                        && probe(gpu,512,256,4,8,1,{"geglu"})));
    ggml_backend_free(gpu);
    return ok ? 0 : 1;
}
