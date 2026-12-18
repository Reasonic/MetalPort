// Fixed-shape MPSGraph bridge. Only tensor metadata and Metal buffers enter
// this file. No user code, command-line options or generated source.
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

struct Node {
    int op, left, right, ndim, item, bf16;
    int dims[4];
    void *ptr;
    int third;
    float scalar;
};

struct Program {
    MPSGraphExecutable *executable;
    id<MTLCommandQueue> queue;
    NSMutableArray<MPSGraphTensorData *> *inputs, *outputs;
    NSMutableArray<id<MTLBuffer>> *scratch, *targets;
    NSMutableArray<NSNumber *> *sizes;
};

extern "C" void dispose(Program *p) { delete p; }

// Evaluate both GELU variants in float. In particular, the cubic term in
// the tanh approximation overflows half even for finite, moderate inputs.
static MPSGraphTensor *gelu(MPSGraph *g, MPSGraphTensor *x, bool approximate) {
    auto scalar = [&](double v) { return [g constantWithScalar:v dataType:MPSDataTypeFloat32]; };
    auto mul = [&](MPSGraphTensor *a, MPSGraphTensor *b) {
        return [g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil];
    };
    auto add = [&](MPSGraphTensor *a, MPSGraphTensor *b) {
        return [g additionWithPrimaryTensor:a secondaryTensor:b name:nil];
    };
    MPSDataType original = x.dataType;
    if (original != MPSDataTypeFloat32) x = [g castTensor:x toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *factor;
    if (approximate) {
        auto cubic = mul(mul(x, x), x);
        auto arg = mul(scalar(0.7978845608028654), add(x, mul(scalar(0.044715), cubic)));
        factor = [g tanhWithTensor:arg name:nil];
    } else {
        factor = [g erfWithTensor:mul(x, scalar(0.7071067811865476)) name:nil];
    }
    auto result = mul(mul(x, scalar(0.5)), add(scalar(1), factor));
    return original == MPSDataTypeFloat32 ? result : [g castTensor:result toType:original name:nil];
}

static MPSGraphTensor *asFloat(MPSGraph *g, MPSGraphTensor *x) {
    return x.dataType == MPSDataTypeFloat32 ? x : [g castTensor:x toType:MPSDataTypeFloat32 name:nil];
}

static MPSGraphTensor *attention(MPSGraph *g, MPSGraphTensor *q, MPSGraphTensor *k,
                                 MPSGraphTensor *v, bool causal, float scale) {
    if (@available(macOS 15.0, *)) {
        MPSGraphTensor *mask = nil;
        if (causal) {
            NSUInteger m = q.shape[2].unsignedIntegerValue, n = k.shape[2].unsignedIntegerValue;
            NSMutableData *data = [NSMutableData dataWithLength:m*n*sizeof(float)];
            if (!data) return nil;
            float *p = static_cast<float *>(data.mutableBytes);
            // PyTorch uses an upper-left triangle even when m != n.
            for (NSUInteger i = 0; i < m; ++i)
                for (NSUInteger j = i+1; j < n; ++j) p[i*n+j] = -INFINITY;
            mask = [g constantWithData:data shape:@[@1, @1, @(m), @(n)] dataType:MPSDataTypeFloat32];
            if (!mask) return nil;
        }
        MPSGraphTensor *out = [g scaledDotProductAttentionWithQueryTensor:asFloat(g, q)
            keyTensor:asFloat(g, k) valueTensor:asFloat(g, v) maskTensor:mask scale:scale name:nil];
        return q.dataType == MPSDataTypeFloat32 ? out : [g castTensor:out toType:q.dataType name:nil];
    }
    return nil;
}

static MPSGraphTensor *rmsNorm(MPSGraph *g, MPSGraphTensor *x, MPSGraphTensor *w, float eps) {
    auto a = asFloat(g, x);
    auto squared = [g multiplicationWithPrimaryTensor:a secondaryTensor:a name:nil];
    auto mean = [g meanOfTensor:squared axes:@[@(x.shape.count-1)] name:nil];
    auto e = [g constantWithScalar:eps dataType:MPSDataTypeFloat32];
    auto shifted = [g additionWithPrimaryTensor:mean secondaryTensor:e name:nil];
    auto scale = [g reciprocalSquareRootWithTensor:shifted name:nil];
    auto norm = [g multiplicationWithPrimaryTensor:a secondaryTensor:scale name:nil];
    auto out = [g multiplicationWithPrimaryTensor:norm secondaryTensor:asFloat(g, w) name:nil];
    return x.dataType == MPSDataTypeFloat32 ? out : [g castTensor:out toType:x.dataType name:nil];
}

static bool build(Program *p, const Node *nodes, int n) {
    MPSGraph *g = [MPSGraph new];
    NSMutableArray<MPSGraphTensor *> *values = [NSMutableArray array];
    NSMutableDictionary *types = [NSMutableDictionary dictionary];
    NSMutableDictionary *feeds = [NSMutableDictionary dictionary];
    NSMutableDictionary *results = [NSMutableDictionary dictionary];
    NSMutableSet *reads = [NSMutableSet set];
    p->scratch = [NSMutableArray array];
    p->targets = [NSMutableArray array];
    p->sizes = [NSMutableArray array];
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    p->queue = [device newCommandQueue];
    if (!p->queue) return false;
    for (int i = 0; i < n; ++i) {
        const Node &r = nodes[i];
        MPSGraphTensor *a = r.left >= 0 ? values[r.left] : nil;
        MPSGraphTensor *b = r.right >= 0 ? values[r.right] : nil;
        MPSGraphTensor *t = nil;
        NSMutableArray *shape = [NSMutableArray array];
        NSUInteger bytes = r.item;
        for (int d = 0; d < r.ndim; ++d) {
            [shape addObject:@(r.dims[d])];
            bytes *= r.dims[d];
        }
        MPSDataType dtype = r.bf16 ? MPSDataTypeBFloat16
                                   : (r.item == 2 ? MPSDataTypeFloat16 : MPSDataTypeFloat32);
        switch (r.op) {
            case 0: t = [g placeholderWithShape:shape dataType:dtype name:nil]; break;
            case 1: t = [g additionWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
            case 2: t = [g subtractionWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
            case 3: t = [g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
            case 4: t = [g matrixMultiplicationWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
            case 5: t = [g reLUWithTensor:a name:nil]; break;
            case 6: t = [g sigmoidWithTensor:a name:nil]; break;
            case 7: t = [g identityWithTensor:a name:nil]; break;
            case 8: t = [g transposeTensor:a dimension:0 withDimension:1 name:nil]; break;
            case 9: {
                // Match the eager SiLU evaluation order. Multiplication by
                // a rounded sigmoid can change a later token decision.
                auto x = asFloat(g, a);
                auto neg = [g negativeWithTensor:x name:nil];
                auto e = [g exponentWithTensor:neg name:nil];
                auto one = [g constantWithScalar:1 dataType:MPSDataTypeFloat32];
                auto denom = [g additionWithPrimaryTensor:one secondaryTensor:e name:nil];
                auto y = [g divisionWithPrimaryTensor:x secondaryTensor:denom name:nil];
                t = dtype == MPSDataTypeFloat32 ? y : [g castTensor:y toType:dtype name:nil];
                break;
            }
            case 10: case 11: t = gelu(g, a, r.op == 11); break;
            case 12: case 13: t = attention(g, a, b, values[r.third], r.op == 13, r.scalar); break;
            case 14: t = rmsNorm(g, a, b, r.scalar); break;
            default: return false;
        }
        if (!t || ![t.shape isEqualToArray:shape] || t.dataType != dtype) return false;
        if (r.op >= 9 && dtype != MPSDataTypeFloat32) {
            // These ops use FP32 internally. A float cast alone may be
            // folded into a downstream multiply, dropping the intermediate
            // rounding even when the layer output is bound to a buffer.
            auto bits = [g reinterpretCastTensor:t toType:MPSDataTypeUInt16 name:nil];
            t = [g reinterpretCastTensor:bits toType:dtype name:nil];
            if (!t) return false;
        }
        [values addObject:t];
        if (!r.ptr) continue;  // Superseded intermediate.
        id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)r.ptr;
        if (buffer.device != device || buffer.length < bytes) return false;
        if (r.op == 0) {
            types[t] = [[MPSGraphShapedType alloc] initWithShape:shape dataType:dtype];
            [reads addObject:[NSValue valueWithPointer:r.ptr]];
        } else if ([reads containsObject:[NSValue valueWithPointer:r.ptr]]) {
            // Mutable state reads the pre-replay value. Publish all updates
            // after the executable finishes reading its inputs.
            id<MTLBuffer> temp = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
            if (!temp) return false;
            [p->scratch addObject:temp];
            [p->targets addObject:buffer];
            [p->sizes addObject:@(bytes)];
            buffer = temp;
        }
        MPSGraphTensorData *data = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:buffer shape:shape dataType:dtype];
        if (r.op == 0) feeds[t] = data;
        else results[t] = data;
    }
    p->executable = [g compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:device]
                                  feeds:types targetTensors:results.allKeys
                       targetOperations:nil compilationDescriptor:nil];
    if (!p->executable || !p->executable.feedTensors ||
        p->executable.targetTensors.count != results.count) return false;
    p->inputs = [NSMutableArray array];
    p->outputs = [NSMutableArray array];
    for (MPSGraphTensor *t in p->executable.feedTensors) [p->inputs addObject:feeds[t]];
    for (MPSGraphTensor *t in p->executable.targetTensors) [p->outputs addObject:results[t]];
    return true;
}

extern "C" Program *compile_graph(const Node *nodes, int n) {
    @autoreleasepool {
        Program *p = new Program();
        @try {
            if (build(p, nodes, n)) return p;
        } @catch (NSException *error) {
            NSLog(@"MetalPort graph compilation failed: %@", error.reason);
        }
        delete p;
        return nullptr;
    }
}

extern "C" bool replay(Program *p) {
    @autoreleasepool {
        @try {
            NSArray *values = [p->executable runWithMTLCommandQueue:p->queue
                 inputsArray:p->inputs resultsArray:p->outputs executionDescriptor:nil];
            if (!values || values.count != p->outputs.count) return false;
            if (p->scratch.count) {
                id<MTLCommandBuffer> cmd = [p->queue commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
                if (!blit) return false;
                for (NSUInteger i = 0; i < p->scratch.count; ++i)
                    [blit copyFromBuffer:p->scratch[i] sourceOffset:0 toBuffer:p->targets[i]
                       destinationOffset:0 size:p->sizes[i].unsignedIntegerValue];
                [blit endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted) return false;
            }
            return true;
        } @catch (NSException *error) {
            NSLog(@"MetalPort graph execution failed: %@", error.reason);
            return false;
        }
    }
}
