// Fixed-shape MPSGraph bridge. Only tensor metadata and Metal buffers enter
// this file. No user code, command-line options or generated source.
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

struct Node {
    int op, left, right, ndim, item, kind;
    int dims[5];
    void *ptr;
    int third;
    float scalar;
    int axis, offset, mask;
};

// The Python owner serializes capture and replay on one thread. Programs
// keep strong references to every buffer they use, including replaced slots.
struct Workspace {
    id<MTLCommandQueue> queue;
    NSMutableArray<id<MTLBuffer>> *slots;
};

extern "C" Workspace *new_pool() {
    @autoreleasepool {
        Workspace *p = new Workspace();
        p->queue = [MTLCreateSystemDefaultDevice() newCommandQueue];
        p->slots = [NSMutableArray array];
        if (!p->queue) { delete p; return nullptr; }
        return p;
    }
}

extern "C" void free_pool(Workspace *p) { delete p; }
extern "C" size_t pool_bytes(Workspace *p) {
    size_t total = 0;
    for (id<MTLBuffer> buffer in p->slots) total += buffer.length;
    return total;
}

struct Program {
    MPSGraphExecutable *executable;
    id<MTLCommandQueue> queue;
    NSMutableArray<MPSGraphTensorData *> *inputs, *outputs;
    NSMutableArray<id<MTLBuffer>> *scratch, *targets;
    NSMutableArray<NSNumber *> *sizes;
    MPSGraphTensorData *state;
    MPSShape *stateShape;
    MPSDataType stateType;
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
                                 MPSGraphTensor *v, bool causal, float scale, MPSGraphTensor *mask, bool narrow) {
    if (@available(macOS 15.0, *)) {
        if (mask && mask.dataType == MPSDataTypeBool) {
            auto zero = [g constantWithScalar:0 dataType:MPSDataTypeFloat32];
            auto negInf = [g constantWithScalar:-INFINITY dataType:MPSDataTypeFloat32];
            mask = [g selectWithPredicateTensor:mask truePredicateTensor:zero falsePredicateTensor:negInf name:nil];
        }
        if (mask) mask = asFloat(g, mask);
        if (![q.shape[1] isEqual:k.shape[1]]) {
            NSUInteger heads = q.shape[1].unsignedIntegerValue;
            NSUInteger groups = k.shape[1].unsignedIntegerValue;
            auto repeat = [&](MPSGraphTensor *x) {
                NSArray *s = x.shape;
                auto view = [g reshapeTensor:x withShape:@[s[0], s[1], @1, s[2], s[3]] name:nil];
                auto b = [g broadcastTensor:view toShape:@[s[0], s[1], @(heads/groups), s[2], s[3]] name:nil];
                return [g reshapeTensor:b withShape:@[s[0], @(heads), s[2], s[3]] name:nil];
            };
            k = repeat(k);
            v = repeat(v);
        }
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
        MPSGraphTensor *out;
        if (mask || ![q.shape[3] isEqual:v.shape[3]]) {
            // The earlier MPS implementation rounds the dot and the softmax
            // result to the input precision. Respect those two boundaries.
            auto x = narrow ? q : asFloat(g, q);
            auto kt = [g transposeTensor:(narrow ? k : asFloat(g, k)) dimension:2 withDimension:3 name:nil];
            auto dot = [g matrixMultiplicationWithPrimaryTensor:x secondaryTensor:kt name:nil];
            auto factor = [g constantWithScalar:scale dataType:dot.dataType];
            auto s = [g multiplicationWithPrimaryTensor:dot secondaryTensor:factor name:nil];
            if (narrow && mask) mask = [g castTensor:mask toType:q.dataType name:nil];
            if (mask) s = [g additionWithPrimaryTensor:s secondaryTensor:mask name:nil];
            auto p = [g softMaxWithTensor:s axis:3 name:nil];
            if (mask) {
                auto maximum = [g reductionMaximumWithTensor:s axis:3 name:nil];
                auto negInf = [g constantWithScalar:-INFINITY dataType:s.dataType];
                auto empty = [g equalWithPrimaryTensor:maximum secondaryTensor:negInf name:nil];
                auto zero = [g constantWithScalar:0 dataType:s.dataType];
                p = [g selectWithPredicateTensor:empty truePredicateTensor:zero falsePredicateTensor:p name:nil];
            }
            out = [g matrixMultiplicationWithPrimaryTensor:p secondaryTensor:(narrow ? v : asFloat(g, v)) name:nil];
        } else {
            out = [g scaledDotProductAttentionWithQueryTensor:asFloat(g, q)
                keyTensor:asFloat(g, k) valueTensor:asFloat(g, v) maskTensor:nil scale:scale name:nil];
        }
        return q.dataType == out.dataType ? out : [g castTensor:out toType:q.dataType name:nil];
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

extern "C" bool seed_graph(Program *p, uint64_t seed) {
    @autoreleasepool {
        @try {
            if (!p->state) return false;
            auto init = [MPSGraph new];
            auto first = [init randomPhiloxStateTensorWithSeed:seed name:nil];
            if (![p->stateShape isEqualToArray:first.shape] || first.dataType != p->stateType)
                return false;
            [init runWithMTLCommandQueue:p->queue feeds:@{} targetOperations:nil
                       resultsDictionary:@{first:p->state}];
            return true;
        } @catch (NSException *error) { return false; }
    }
}

// The control-flow blocks build their operations synchronously. Keep
// node numbering stable across both branches, including nested conditions.
struct Builder {
    Program *p;
    const Node *nodes;
    Workspace *pool;
    MPSGraph *g = [MPSGraph new];
    NSMutableArray<MPSGraphTensor *> *values = [NSMutableArray array];
    NSMutableDictionary *types = [NSMutableDictionary dictionary];
    NSMutableDictionary *feeds = [NSMutableDictionary dictionary];
    NSMutableDictionary *results = [NSMutableDictionary dictionary];
    NSMutableSet *reads = [NSMutableSet set];
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    MPSGraphTensor *rng = nil;
    id<MTLBuffer> nextState = nil;

    bool emit(int start, int end);
    bool build(int n);
};

bool Builder::emit(int start, int end) {
    for (int i = start; i < end; ++i) {
        const int index = i;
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
        MPSDataType dtype = r.item == 2 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        if (r.kind == 1) dtype = MPSDataTypeBFloat16;
        if (r.kind == 2) dtype = MPSDataTypeInt64;
        if (r.kind == 3) dtype = MPSDataTypeInt32;
        if (r.kind == 4) dtype = MPSDataTypeBool;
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
            case 12: case 13: t = attention(g, a, b, values[r.third], r.op == 13, r.scalar, r.mask ? values[r.mask-1] : nil, r.axis == 1); break;
            case 14: t = rmsNorm(g, a, b, r.scalar); break;
            case 15: t = [g reshapeTensor:a withShape:shape name:nil]; break;
            case 16: t = [g transposeTensor:a dimension:r.axis withDimension:r.offset name:nil]; break;
            case 17: t = [g sliceTensor:a dimension:r.axis start:r.offset length:r.dims[r.axis] name:nil]; break;
            case 18: t = [g broadcastTensor:a toShape:shape name:nil]; break;
            case 19: t = [g castTensor:a toType:dtype name:nil]; break;
            case 20: t = [g concatTensor:a withTensor:b dimension:r.axis name:nil]; break;
            case 21: t = [g cosWithTensor:a name:nil]; break;
            case 22: t = [g sinWithTensor:a name:nil]; break;
            case 23: t = [g negativeWithTensor:a name:nil]; break;
            case 24: t = [g reciprocalSquareRootWithTensor:a name:nil]; break;
            case 25: t = [g meanOfTensor:a axes:@[@(r.axis)] name:nil]; break;
            case 26: t = [g gatherWithUpdatesTensor:a indicesTensor:b axis:0 batchDimensions:0 name:nil]; break;
            case 27: t = [g scatterWithDataTensor:a updatesTensor:b indicesTensor:values[r.third]
                                             axis:r.axis mode:MPSGraphScatterModeSet name:nil]; break;
            case 28: {
                auto x = asFloat(g, a);
                auto mean = [g meanOfTensor:x axes:@[@(r.ndim-1)] name:nil];
                // Center before the multiply to avoid cancellation in narrow, high-offset rows.
                auto centered = [g subtractionWithPrimaryTensor:x secondaryTensor:mean name:nil];
                auto square = [g multiplicationWithPrimaryTensor:centered secondaryTensor:centered name:nil];
                auto var = [g meanOfTensor:square axes:@[@(r.ndim-1)] name:nil];
                auto eps = [g constantWithScalar:r.scalar dataType:MPSDataTypeFloat32];
                auto variance = [g additionWithPrimaryTensor:var secondaryTensor:eps name:nil];
                auto scale = [g reciprocalSquareRootWithTensor:variance name:nil];
                auto y = [g multiplicationWithPrimaryTensor:centered secondaryTensor:scale name:nil];
                if (b) y = [g multiplicationWithPrimaryTensor:y secondaryTensor:asFloat(g, b) name:nil];
                if (r.third >= 0)
                    y = [g additionWithPrimaryTensor:y secondaryTensor:asFloat(g, values[r.third]) name:nil];
                t = dtype == MPSDataTypeFloat32 ? y : [g castTensor:y toType:dtype name:nil];
                break;
            }
            case 29: t = [g constantWithScalar:r.scalar shape:shape dataType:dtype]; break;
            case 32: {
                auto exponent = [g constantWithScalar:2.0 dataType:dtype];
                t = [g powerWithPrimaryTensor:a secondaryTensor:exponent name:nil];
                break;
            }
            case 33: {
                // 1D convolutions are embedded in height-one NCHW tensors.
                auto desc = [MPSGraphConvolution2DOpDescriptor
                    descriptorWithStrideInX:r.axis strideInY:r.axis dilationRateInX:1 dilationRateInY:1
                    groups:r.mask paddingLeft:r.offset paddingRight:r.offset
                    paddingTop:(r.third ? 0 : r.offset) paddingBottom:(r.third ? 0 : r.offset)
                    paddingStyle:MPSGraphPaddingStyleExplicit dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                    weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
                t = [g convolution2DWithSourceTensor:a weightsTensor:b descriptor:desc name:nil];
                break;
            }
            case 34: t = [g tanhWithTensor:a name:nil]; break;
            case 35: {
                auto value = [g constantWithScalar:r.scalar dataType:a.dataType];
                t = [g selectWithPredicateTensor:b truePredicateTensor:value falsePredicateTensor:a name:nil];
                break;
            }
            case 36: {
                auto value = [g constantWithScalar:r.scalar dataType:a.dataType];
                t = [g equalWithPrimaryTensor:a secondaryTensor:value name:nil];
                break;
            }
            case 37: {
                auto flat = [g reshapeTensor:a withShape:@[@(-1)] name:nil];
                auto flag = [g reductionAndWithTensor:flat axis:0 name:nil];
                t = [g castTensor:flag toType:MPSDataTypeBool name:nil];
                break;
            }
            case 38: t = [g logicalANDWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
            case 39: {
                auto flat = [g reshapeTensor:asFloat(g, a) withShape:@[@(-1)] name:nil];
                auto count = [g reductionSumWithTensor:flat axis:0 name:nil];
                t = [g castTensor:count toType:MPSDataTypeInt64 name:nil];
                break;
            }
            case 30: case 31: {
                if (!rng) {
                    auto sample = [g randomPhiloxStateTensorWithSeed:0 name:nil];
                    p->stateShape = sample.shape;
                    p->stateType = sample.dataType;
                    rng = [g placeholderWithShape:sample.shape dataType:sample.dataType name:nil];
                    types[rng] = [[MPSGraphShapedType alloc] initWithShape:sample.shape dataType:sample.dataType];
                    NSUInteger size = (sample.dataType & 0xff) / 8;
                    for (NSNumber *dim in sample.shape) size *= dim.unsignedIntegerValue;
                    if (size == 0 || size > 1024) return false;
                    id<MTLBuffer> input = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
                    id<MTLBuffer> next = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
                    if (!input || !next) return false;
                    p->state = [[MPSGraphTensorData alloc] initWithMTLBuffer:input shape:sample.shape dataType:sample.dataType];
                    feeds[rng] = p->state;
                    nextState = next;
                    [p->scratch addObject:next];
                    [p->targets addObject:input];
                    [p->sizes addObject:@(size)];
                }
                auto dist = r.op == 30 ? MPSGraphRandomDistributionUniform : MPSGraphRandomDistributionNormal;
                auto desc = [MPSGraphRandomOpDescriptor descriptorWithDistribution:dist dataType:MPSDataTypeFloat32];
                auto pair = [g randomTensorWithShape:shape descriptor:desc stateTensor:rng name:nil];
                t = pair[0];
                rng = pair[1];
                break;
            }
            case 40: {
                const int first = i + 1, second = r.third, stop = r.axis;
                if (!a || first >= second || second >= stop || stop > end) return false;
                int count = 1;
                while (stop + count - 1 < end && nodes[stop + count - 1].op == 41) ++count;
                auto resultsFor = ^NSArray<MPSGraphTensor *> *(bool yes) {
                    int begin = yes ? first : second, limit = yes ? second : stop;
                    if (!emit(begin, limit)) return @[];
                    NSMutableArray *list = [NSMutableArray arrayWithCapacity:count];
                    for (int j = 0; j < count; ++j) {
                        const Node &output = nodes[j ? stop + j - 1 : index];
                        int value = yes ? output.offset : output.mask;
                        if (value < begin || value >= limit) return @[];
                        [list addObject:values[value]];
                    }
                    return list;
                };
                auto outputs = [g ifWithPredicateTensor:a thenBlock:^NSArray *{
                    return resultsFor(true);
                } elseBlock:^NSArray *{
                    return resultsFor(false);
                } name:nil];
                if (outputs.count != count) return false;
                t = outputs[0];
                for (int j = 1; j < count; ++j) values[stop + j - 1] = outputs[j];
                i = stop - 1;
                break;
            }
            case 41: t = values[i]; break;
            case 42: {
                auto flat = [g reshapeTensor:a withShape:@[@(-1)] name:nil];
                auto flag = [g reductionOrWithTensor:flat axis:0 name:nil];
                t = [g castTensor:flag toType:MPSDataTypeBool name:nil];
                break;
            }
            case 43: case 44: case 45: case 46: {
                auto value = [g constantWithScalar:r.scalar dataType:a.dataType];
                if (r.op == 43) t = [g lessThanWithPrimaryTensor:a secondaryTensor:value name:nil];
                if (r.op == 44) t = [g lessThanOrEqualToWithPrimaryTensor:a secondaryTensor:value name:nil];
                if (r.op == 45) t = [g greaterThanWithPrimaryTensor:a secondaryTensor:value name:nil];
                if (r.op == 46) t = [g greaterThanOrEqualToWithPrimaryTensor:a secondaryTensor:value name:nil];
                break;
            }
            default: return false;
        }
        if (!t || ![t.shape isEqualToArray:shape] || t.dataType != dtype) {
            NSLog(@"MetalPort graph node %d op %d expected %@ type %u, got %@ type %u",
                  i, r.op, shape, (unsigned)dtype, t.shape, (unsigned)t.dataType);
            return false;
        }
        if (r.item == 2 && ((r.op >= 1 && r.op <= 4) || (r.op >= 9 && r.op <= 14) || r.op == 19 || r.op == 28)) {
            // These ops use FP32 internally. A float cast alone may be
            // folded into a downstream multiply, dropping the intermediate
            // rounding even when the layer output is bound to a buffer.
            auto bits = [g reinterpretCastTensor:t toType:MPSDataTypeUInt16 name:nil];
            t = [g reinterpretCastTensor:bits toType:dtype name:nil];
            if (!t) return false;
        }
        values[index] = t;
        if (!r.ptr) continue;  // Superseded intermediate.
        id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)r.ptr;
        if (buffer.device != device || buffer.length < bytes) return false;
        if (r.op == 0) {
            types[t] = [[MPSGraphShapedType alloc] initWithShape:shape dataType:dtype];
            [reads addObject:[NSValue valueWithPointer:r.ptr]];
        } else if ([reads containsObject:[NSValue valueWithPointer:r.ptr]]) {
            // Mutable state reads the pre-replay value. Publish all updates
            // after the executable finishes reading its inputs.
            NSUInteger slot = p->scratch.count - (rng ? 1 : 0);
            id<MTLBuffer> temp = slot < pool->slots.count ? pool->slots[slot] : nil;
            if (!temp || temp.length < bytes) {
                temp = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
                if (!temp) return false;
                if (slot == pool->slots.count) [pool->slots addObject:temp];
                else pool->slots[slot] = temp;
            }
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
    return true;
}

bool Builder::build(int n) {
    p->scratch = [NSMutableArray array];
    p->targets = [NSMutableArray array];
    p->sizes = [NSMutableArray array];
    p->queue = pool->queue;
    if (!p->queue) return false;
    for (int i = 0; i < n; ++i) [values addObject:(id)[NSNull null]];
    if (!emit(0, n)) return false;
    if (rng) results[rng] = [[MPSGraphTensorData alloc] initWithMTLBuffer:nextState
                                shape:p->stateShape dataType:p->stateType];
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

extern "C" Program *compile_graph_v2(const Node *nodes, int n, Workspace *pool) {
    @autoreleasepool {
        Program *p = new Program();
        @try {
            if (pool && Builder{p, nodes, pool}.build(n)) return p;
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
