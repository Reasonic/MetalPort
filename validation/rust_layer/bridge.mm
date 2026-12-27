// b13044 adapter. GGML builds the control graph and lowers it once for Rust.
// No private Metal API, global hooks or changes to the library are needed.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-metal.h"
#include "ggml-metal-ops.h"
#include <cassert>
#include <cmath>
#include <vector>

extern "C" void record_event(void *,unsigned,void *,size_t,size_t,size_t,size_t,size_t,size_t);

// The pinned encoder uses only these selectors. Unsupported messages abort
// the benchmark instead of silently omitting instructions.
@interface LayerRecorder : NSObject {
@public void *plan;
}
@end
@implementation LayerRecorder
- (id)computeCommandEncoderWithDispatchType:(MTLDispatchType)t {
    assert(t==MTLDispatchTypeConcurrent);
    return self;
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)p {
    assert(p);
    record_event(plan,0,p,0,0,0,0,0,0);
}
- (void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    assert(i<31 && (!b ? !o : o<=b.length));
    record_event(plan,1,b,i,o,0,0,0,0);
}
- (void)setBytes:(const void *)data length:(NSUInteger)n atIndex:(NSUInteger)i {
    assert(data && n && n<=4096 && i<31);
    record_event(plan,2,const_cast<void *>(data),i,n,0,0,0,0);
}
- (void)setThreadgroupMemoryLength:(NSUInteger)n atIndex:(NSUInteger)i {
    record_event(plan,3,nullptr,i,n,0,0,0,0);
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    record_event(plan,4,nullptr,g.width,g.height,g.depth,t.width,t.height,t.depth);
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)s {
    assert(s==MTLBarrierScopeBuffers);
    record_event(plan,5,nullptr,0,0,0,0,0,0);
}
- (void)endEncoding { record_event(plan,6,nullptr,0,0,0,0,0,0); }
@end

struct Session {
    ggml_backend_t gpu;
    ggml_context *ctx;
    ggml_cgraph *graph;
    ggml_backend_buffer_t storage;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> encoder;
    NSAutoreleasePool *pool;
    id<MTLComputePipelineState> kv;
};
extern "C" {
Session *open_session() {
    auto *s = new Session{};
    s->pool = [NSAutoreleasePool new];
    s->gpu = ggml_backend_metal_init();
    assert(s->gpu && ggml_backend_is_metal(s->gpu));
    s->ctx=ggml_init({4<<20,nullptr,true});
    s->graph=ggml_new_graph(s->ctx);
    auto dev=(ggml_metal_device_t)s->gpu->device->context;
    auto device=(id<MTLDevice>)ggml_metal_device_get_obj(dev);
    s->queue=[device newCommandQueue];
    assert(s->queue);
    return s;
}
void close_session(Session *s) {
    [s->kv release];
    [s->queue release];
    ggml_backend_buffer_free(s->storage);
    ggml_free(s->ctx);
    ggml_backend_free(s->gpu);
    [s->pool drain];
    delete s;
}
ggml_context *graph_context(Session *s) { return s->ctx; }
void allocate_graph(Session *s,ggml_tensor *out) {
    ggml_set_name(out,"result_output");
    ggml_set_output(out);
    ggml_build_forward_expand(s->graph,out);
    s->storage=ggml_backend_alloc_ctx_tensors(s->ctx,s->gpu);
    assert(s->storage);
    for(int i=0;i<ggml_graph_n_nodes(s->graph);++i)
        assert(ggml_backend_supports_op(s->gpu,ggml_graph_node(s->graph,i)));
}
void compile_graph(Session *s,void *plan) {
    auto device=(ggml_metal_device_t)s->gpu->device->context;
    LayerRecorder *builder=[LayerRecorder new];
    builder->plan=plan;
    const int n=ggml_graph_n_nodes(s->graph);
    auto enc=ggml_metal_op_init(device,builder,s->graph,ggml_metal_device_get_fusion_info(device),
                                0,n,true,false,0);
    std::vector<ggml_tensor *> nodes;
    for(int i=0;i<n;++i) {
        auto *node=ggml_graph_node(s->graph,i);
        if(!ggml_op_is_empty(node->op) && !ggml_is_empty(node)) nodes.push_back(node);
    }
    assert(ggml_metal_op_n_nodes(enc)==int(nodes.size()));
    for(int i=0;i<int(nodes.size());){
        if(nodes[i]->op==GGML_OP_CPY)
            record_event(plan,7,nodes[i],0,0,0,0,0,0);
        int count=ggml_metal_op_encode(enc,i);
        assert(count>0 && count<=int(nodes.size())-i);
        if(nodes[i]->op==GGML_OP_CPY) assert(count==1);
        i+=count;
    }
    ggml_metal_op_free(enc);
    [builder release];
}
void *kv_pipeline(Session *s,const char *src) {
    NSError *error=nil;
    MTLCompileOptions *opts=[MTLCompileOptions new];
    opts.mathMode=MTLMathModeSafe;
    id<MTLLibrary> lib=[s->queue.device newLibraryWithSource:[NSString stringWithUTF8String:src]
                           options:opts error:&error];
    if(!lib) { NSLog(@"%@",error); abort(); }
    id<MTLFunction> fn=[lib newFunctionWithName:@"pack_kv"];
    s->kv=[s->queue.device newComputePipelineStateWithFunction:fn error:&error];
    [opts release]; [fn release]; [lib release];
    assert(s->kv && s->kv.maxTotalThreadsPerThreadgroup>=128);
    return s->kv;
}
void *tensor_buffer(ggml_tensor *t,size_t *offset) {
    // V is a full-size head reshape of its projection. Reject slices.
    assert(ggml_is_contiguous(t) && t->buffer);
    if (t->view_src) {
        assert(t->op == GGML_OP_RESHAPE && t->data == t->view_src->data &&
               ggml_nbytes(t) == ggml_nbytes(t->view_src));
    }
    auto b=ggml_metal_buffer_get_id((ggml_metal_buffer_t)t->buffer->context,t);
    assert(b.metal && b.offs%16==0 && b.offs+ggml_nbytes(t)<=[(id<MTLBuffer>)b.metal length]);
    *offset=b.offs;
    return b.metal;
}
void invalidate(Session *s) {
    for(int i=0;i<ggml_graph_n_nodes(s->graph);++i) {
        auto *t=ggml_graph_node(s->graph,i);
        if(!t->view_src && t->op!=GGML_OP_NONE)
            ggml_backend_tensor_memset(t,0xff,0,ggml_nbytes(t));
    }
}
void control(Session *s) {
    assert(ggml_backend_graph_compute(s->gpu,s->graph)==GGML_STATUS_SUCCESS);
}
void *begin_metal(Session *s) {
    s->cb=[s->queue commandBuffer];
    s->encoder=[s->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    assert(s->encoder);
    return s->encoder;
}
void pipeline(id<MTLComputeCommandEncoder> enc,id<MTLComputePipelineState> p) { [enc setComputePipelineState:p]; }
void buffer(id<MTLComputeCommandEncoder> enc,id<MTLBuffer> b,size_t i,size_t o) { [enc setBuffer:b offset:o atIndex:i]; }
void offset_only(id<MTLComputeCommandEncoder> enc,size_t i,size_t o) { [enc setBufferOffset:o atIndex:i]; }
void constant_data(id<MTLComputeCommandEncoder> enc,const void *p,size_t i,size_t n) { [enc setBytes:p length:n atIndex:i]; }
void scratch(id<MTLComputeCommandEncoder> enc,size_t i,size_t n) { [enc setThreadgroupMemoryLength:n atIndex:i]; }
void dispatch_groups(id<MTLComputeCommandEncoder> enc,const size_t *v) {
    [enc dispatchThreadgroups:MTLSizeMake(v[0],v[1],v[2]) threadsPerThreadgroup:MTLSizeMake(v[3],v[4],v[5])];
}
void barrier(id<MTLComputeCommandEncoder> enc) { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
void finish_metal(Session *s) {
    [s->encoder endEncoding];
    [s->cb commit];
    [s->cb waitUntilCompleted];
    if(s->cb.status!=MTLCommandBufferStatusCompleted) {
        NSLog(@"Metal failure %@",s->cb.error);
        abort();
    }
}
void *pool_start() { return [NSAutoreleasePool new]; }
void pool_end(NSAutoreleasePool *pool) { [pool drain]; }
}
