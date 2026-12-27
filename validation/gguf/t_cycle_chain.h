// Ordered submission for a chain of small graphs. Included at the end of ggml-metal-context.m.
//
// While "hold" is on, nothing waits for the GPU. Graph inputs that the scheduler would write
// straight into shared memory are kept aside and copied by the GPU just before the graph that
// reads them, so a graph may be submitted while an earlier one with the same buffers still runs.
// Rows of the draft's two model inputs can come from an earlier graph instead of the CPU:
// the embedding of the token it picked and its hidden state.
//
// One worker thread, one queue. All waiting outside hold is unchanged.

#define MP_CHAIN_SLOTS 8
#define MP_CHAIN_STAGE (64u << 20)

struct mp_chain_copy { id<MTLBuffer> src; size_t from; struct ggml_metal_buffer_id dst; size_t size; };
struct mp_chain_row  { bool state; int row; id<MTLBuffer> src; size_t from; };
// Where a graph left a result. The tensor itself may be gone once the next graph is built.
struct mp_chain_view { struct ggml_metal_buffer_id id; const void * data; int64_t width, rows; size_t stride; };
struct mp_chain_pick { int slot; struct mp_chain_view scores, state; };

static struct {
    bool ready, hold, grab, trace;
    ggml_metal_t ctx;                       // any context, for the device and the library
    id<MTLBuffer> stage, tokens, best, embd, state, table;
    size_t table_offset, head, since, embd_bytes, state_bytes;
    struct ggml_tensor weight;              // shape and type only
    struct mp_chain_view scores, states;
    struct mp_chain_copy copies[256]; int n_copies;
    struct mp_chain_row rows[16];     int n_rows;
    struct mp_chain_pick pick;        bool has_pick;
    id<MTLCommandBuffer> last;              // newest command buffer that uses these buffers or a held graph
} mp_chain;

static struct ggml_metal_buffer_id mp_chain_id(id<MTLBuffer> b, size_t offset) {
    return (struct ggml_metal_buffer_id) { b, offset };
}

static void mp_chain_track(id<MTLCommandBuffer> cb) {
    if (mp_chain.last) [mp_chain.last release];
    mp_chain.last = [cb retain];
}

// Real wait, for anything that frees or reuses memory.
void mp_chain_drain(void) {
    if (mp_chain.last) {
        [mp_chain.last waitUntilCompleted];
        [mp_chain.last release];
        mp_chain.last = nil;
    }
    mp_chain.head = mp_chain.since = 0;
}

static size_t mp_chain_keep(const void * data, size_t size) {
    const size_t room = (size + 255) & ~(size_t) 255;
    size_t skip = mp_chain.head + room > MP_CHAIN_STAGE ? MP_CHAIN_STAGE - mp_chain.head : 0;
    // Never write over bytes that a queued copy may still read.
    if (mp_chain.since + skip + room > MP_CHAIN_STAGE) {
        if (mp_chain.n_copies) GGML_ABORT("draft inputs do not fit");
        mp_chain_drain();
        skip = 0;
    }
    if (skip) mp_chain.head = 0;
    const size_t at = mp_chain.head;
    memcpy((char *) mp_chain.stage.contents + at, data, size);
    mp_chain.head += room;
    mp_chain.since += skip + room;
    return at;
}

static void mp_chain_queue(id<MTLBuffer> src, size_t from, struct ggml_metal_buffer_id dst, size_t size) {
    GGML_ASSERT(mp_chain.n_copies < 256);
    mp_chain.copies[mp_chain.n_copies++] = (struct mp_chain_copy) { src, from, dst, size };
}

// Returns true if the write was taken over.
bool mp_chain_write(struct ggml_tensor * t, const void * data, size_t offset, size_t size) {
    if (!mp_chain.hold) return false;
    struct ggml_metal_buffer_id dst = ggml_metal_get_buffer_id(t);
    GGML_ASSERT(dst.metal);
    const bool embd = strstr(t->name, "mtp_tok_embd") != NULL, state = strstr(t->name, "mtp_h_input") != NULL;
    if (mp_chain.n_rows && (embd || state)) {
        const size_t bytes = t->nb[1];
        GGML_ASSERT(offset == 0 && size == ggml_nbytes(t) && bytes == (embd ? mp_chain.embd_bytes : mp_chain.state_bytes));
        for (int64_t r = 0; r < t->ne[1]; ++r) {
            const struct mp_chain_row * from = NULL;
            for (int i = 0; i < mp_chain.n_rows; ++i) {
                if (mp_chain.rows[i].src && mp_chain.rows[i].state == state && mp_chain.rows[i].row == r) from = &mp_chain.rows[i];
            }
            struct ggml_metal_buffer_id to = mp_chain_id(dst.metal, dst.offs + r*bytes);
            if (from) {
                mp_chain_queue(from->src, from->from, to, bytes);
                ((struct mp_chain_row *) from)->src = nil;
            } else {
                mp_chain_queue(mp_chain.stage, mp_chain_keep((const char *) data + r*bytes, bytes), to, bytes);
            }
        }
        return true;
    }
    dst.offs += offset;
    mp_chain_queue(mp_chain.stage, mp_chain_keep(data, size), dst, size);
    return true;
}

static struct mp_chain_view mp_chain_look(const struct ggml_tensor * t) {
    return (struct mp_chain_view) { ggml_metal_get_buffer_id(t), t->data, t->ne[0], ggml_nrows(t), t->nb[1] };
}

// Scores and hidden rows stay where the graph wrote them.
bool mp_chain_read(const struct ggml_tensor * t) {
    if (!mp_chain.hold && !mp_chain.grab) return false;
    if (strcmp(t->name, "result_output") == 0) { mp_chain.scores = mp_chain_look(t); return true; }
    if (strncmp(t->name, "h_nextn", 7) == 0)   { mp_chain.states = mp_chain_look(t); return true; }
    return false;
}

static struct ggml_metal_pipeline_with_params mp_chain_pipeline(const char * name) {
    struct ggml_metal_pipeline_with_params p = ggml_metal_library_get_pipeline(mp_chain.ctx->lib, name);
    return p.pipeline ? p : ggml_metal_library_compile_pipeline(mp_chain.ctx->lib, name, name, NULL);
}

static void mp_chain_encode_pick(id<MTLCommandBuffer> cb) {
    if (!mp_chain.has_pick) return;
    mp_chain.has_pick = false;
    const struct mp_chain_pick p = mp_chain.pick;
    int32_t n = (int32_t) p.scores.width, parts = (n + 511)/512;
    ggml_metal_encoder_t e = ggml_metal_encoder_init(cb, false);   // serial: each step sees the one before
    ggml_metal_encoder_set_pipeline(e, mp_chain_pipeline("kernel_mp_chain_part"));
    ggml_metal_encoder_set_buffer(e, p.scores.id, 0);
    ggml_metal_encoder_set_buffer(e, mp_chain_id(mp_chain.best, 0), 1);
    ggml_metal_encoder_set_bytes(e, &n, 4, 2);
    ggml_metal_encoder_dispatch_threadgroups(e, parts, 1, 1, 32, 1, 1);
    ggml_metal_encoder_set_pipeline(e, mp_chain_pipeline("kernel_mp_chain_best"));
    ggml_metal_encoder_set_buffer(e, mp_chain_id(mp_chain.best, 0), 0);
    ggml_metal_encoder_set_buffer(e, mp_chain_id(mp_chain.tokens, 4*p.slot), 1);
    ggml_metal_encoder_set_bytes(e, &parts, 4, 2);
    ggml_metal_encoder_dispatch_threadgroups(e, 1, 1, 1, 32, 1, 1);
    // The library's own row gather for this weight type.
    const struct ggml_tensor * w = &mp_chain.weight;
    ggml_metal_kargs_get_rows args = {
        .ne00t = (int32_t) (ggml_is_quantized(w->type) ? w->ne[0]/16 : w->ne[0]), .ne00 = (int32_t) w->ne[0],
        .nb01 = w->nb[1], .nb02 = w->nb[2], .nb03 = w->nb[3], .ne10 = 1, .nb10 = 4, .nb11 = 4, .nb12 = 4,
        .nb1 = mp_chain.embd_bytes, .nb2 = mp_chain.embd_bytes, .nb3 = mp_chain.embd_bytes };
    struct ggml_metal_pipeline_with_params rows = ggml_metal_library_get_pipeline_get_rows(mp_chain.ctx->lib, w->type);
    const int nth = MIN(args.ne00t, ggml_metal_pipeline_max_theads_per_threadgroup(rows));
    ggml_metal_encoder_set_pipeline(e, rows);
    ggml_metal_encoder_set_bytes(e, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(e, mp_chain_id(mp_chain.table, mp_chain.table_offset), 1);
    ggml_metal_encoder_set_buffer(e, mp_chain_id(mp_chain.tokens, 4*p.slot), 2);
    ggml_metal_encoder_set_buffer(e, mp_chain_id(mp_chain.embd, p.slot*mp_chain.embd_bytes), 3);
    ggml_metal_encoder_dispatch_threadgroups(e, (args.ne00t + nth - 1)/nth, 1, 1, nth, 1, 1);
    int32_t quads = (int32_t) (mp_chain.state_bytes/16);
    ggml_metal_encoder_set_pipeline(e, mp_chain_pipeline("kernel_mp_chain_copy"));
    ggml_metal_encoder_set_buffer(e, p.state.id, 0);
    ggml_metal_encoder_set_buffer(e, mp_chain_id(mp_chain.state, p.slot*mp_chain.state_bytes), 1);
    ggml_metal_encoder_dispatch_threadgroups(e, (quads + 63)/64, 1, 1, 64, 1, 1);
    ggml_metal_encoder_end_encoding(e);
    ggml_metal_encoder_free(e);
}

// Before the first node of a graph.
static void mp_chain_before(id<MTLCommandBuffer> cb) {
    mp_chain_encode_pick(cb);
    for (int i = 0; i < mp_chain.n_rows; ++i) {
        if (mp_chain.rows[i].src) GGML_ABORT("draft input %d was never written", mp_chain.rows[i].row);
    }
    mp_chain.n_rows = 0;
    if (mp_chain.n_copies) {
        id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
        for (int i = 0; i < mp_chain.n_copies; ++i) {
            const struct mp_chain_copy c = mp_chain.copies[i];
            [e copyFromBuffer:c.src sourceOffset:c.from toBuffer:c.dst.metal destinationOffset:c.dst.offs size:c.size];
        }
        [e endEncoding];
        mp_chain.n_copies = 0;
    }
}

// On the last command buffer of a graph.
static void mp_chain_after(id<MTLCommandBuffer> cb) {
    if (mp_chain.hold || mp_chain.grab) mp_chain_track(cb);
}

static void mp_chain_note(id<MTLCommandBuffer> cb, int nodes, int from) {
    if (!mp_chain.trace) return;
    const double at = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-6;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        fprintf(stderr, "MPTRACE GPU %d %d %.4f %.4f %.4f\n", nodes, from, at, done.GPUStartTime*1e3, done.GPUEndTime*1e3);
    }];
}

// ---- called by the worker, through ggml_backend_reg_get_proc_address("mp_chain_api") ----

static bool mp_chain_setup(ggml_backend_t backend, const struct ggml_tensor * weight, size_t state_bytes) {
    if (mp_chain.ready) return true;
    mp_chain.trace = getenv("T_CYCLE_TRACE") != NULL;
    if (!weight || !weight->data || !ggml_is_matrix(weight) || !ggml_is_contiguous(weight)) return false;
    mp_chain.ctx = backend->context;
    id<MTLDevice> dev = ggml_metal_device_get_obj(mp_chain.ctx->dev);
    if (!ggml_metal_device_get_props(mp_chain.ctx->dev)->use_shared_buffers) return false;
    const size_t page = 16384, at = (size_t) weight->data, start = at & ~(page - 1);
    // Wraps the mapped file pages, no copy of the weights.
    mp_chain.table = [dev newBufferWithBytesNoCopy:(void *) start length:(at + ggml_nbytes(weight) - start + page - 1) & ~(page - 1)
                                           options:MTLResourceStorageModeShared deallocator:nil];
    if (!mp_chain.table) return false;
    if (@available(macOS 15.0, *)) {
        MTLResidencySetDescriptor * d = [[MTLResidencySetDescriptor alloc] init];
        id<MTLResidencySet> set = [dev newResidencySetWithDescriptor:d error:nil];
        [d release];
        if (set) {
            [set addAllocation:mp_chain.table]; [set commit]; [set requestResidency];
            [ggml_metal_device_get_queue(mp_chain.ctx->dev) addResidencySet:set];
        }
    }
    mp_chain.table_offset = at - start;
    mp_chain.weight = *weight;
    mp_chain.embd_bytes = weight->ne[0]*sizeof(float);
    mp_chain.state_bytes = state_bytes;
    mp_chain.stage  = [dev newBufferWithLength:MP_CHAIN_STAGE options:MTLResourceStorageModeShared];
    mp_chain.tokens = [dev newBufferWithLength:page options:MTLResourceStorageModeShared];
    mp_chain.best   = [dev newBufferWithLength:65536 options:MTLResourceStorageModePrivate];
    mp_chain.embd   = [dev newBufferWithLength:MP_CHAIN_SLOTS*mp_chain.embd_bytes options:MTLResourceStorageModePrivate];
    mp_chain.state  = [dev newBufferWithLength:MP_CHAIN_SLOTS*state_bytes options:MTLResourceStorageModePrivate];
    return mp_chain.ready = mp_chain.stage && mp_chain.tokens && mp_chain.best && mp_chain.embd && mp_chain.state;
}

static void mp_chain_hold(bool on) { mp_chain.hold = on && mp_chain.ready; }
static void mp_chain_grab(bool on) {
    mp_chain.grab = on && mp_chain.ready;
    if (on) memset(&mp_chain.scores, 0, sizeof(mp_chain.scores)), memset(&mp_chain.states, 0, sizeof(mp_chain.states));
}

// Pick the best token of the graph just submitted. Runs before the next graph, or at once with flush.
static void mp_chain_choose(int slot) {
    GGML_ASSERT(!mp_chain.has_pick && mp_chain.scores.data && mp_chain.states.data && slot < MP_CHAIN_SLOTS && mp_chain.scores.width <= 512*8192 &&
        mp_chain.scores.rows == 1 && mp_chain.states.rows == 1 && mp_chain.states.stride == mp_chain.state_bytes);
    mp_chain.pick = (struct mp_chain_pick) { slot, mp_chain.scores, mp_chain.states };
    mp_chain.has_pick = true;
    mp_chain.scores.data = mp_chain.states.data = NULL;
}

// Next graph: input row `row` takes the token and the hidden state of a slot.
static void mp_chain_feed(int row, int slot) {
    GGML_ASSERT(mp_chain.n_rows + 2 <= 16);
    mp_chain.rows[mp_chain.n_rows++] = (struct mp_chain_row) { false, row, mp_chain.embd,  slot*mp_chain.embd_bytes };
    mp_chain.rows[mp_chain.n_rows++] = (struct mp_chain_row) { true,  row, mp_chain.state, slot*mp_chain.state_bytes };
}

// Next graph: hidden-state row `row` is row `from` of the hidden rows grabbed last.
static void mp_chain_follow(int row, int from) {
    GGML_ASSERT(mp_chain.n_rows < 16 && mp_chain.states.data && from < mp_chain.states.rows && mp_chain.states.stride == mp_chain.state_bytes);
    mp_chain.rows[mp_chain.n_rows++] = (struct mp_chain_row) { true, row, mp_chain.states.id.metal, mp_chain.states.id.offs + from*mp_chain.states.stride };
}

static void mp_chain_flush(void) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ggml_metal_device_get_queue(mp_chain.ctx->dev) commandBufferWithUnretainedReferences];
        mp_chain_encode_pick(cb);
        mp_chain_note(cb, -1, 0);
        [cb commit];
        mp_chain_track(cb);
    }
}

// The picked tokens after flush. NULL if the GPU reported an error.
// Spinning on a shared event or on shared memory is no faster (t_cycle_latency.mm).
static const int32_t * mp_chain_tokens(void) {
    [mp_chain.last waitUntilCompleted];
    if (mp_chain.last.status != MTLCommandBufferStatusCompleted) return NULL;
    mp_chain.since = 0;   // everything staged so far was read before the pick
    return mp_chain.tokens.contents;
}

static const float * mp_chain_scores(void) { return mp_chain.scores.data; }
static const float * mp_chain_states(void) { return mp_chain.states.data; }

const void * mp_chain_api(void) {
    static const struct {
        bool (*setup)(ggml_backend_t, const struct ggml_tensor *, size_t);
        void (*hold)(bool); void (*grab)(bool); void (*choose)(int); void (*feed)(int, int); void (*follow)(int, int);
        void (*flush)(void); const int32_t * (*tokens)(void); const float * (*scores)(void); const float * (*states)(void); void (*drain)(void);
    } api = { mp_chain_setup, mp_chain_hold, mp_chain_grab, mp_chain_choose, mp_chain_feed, mp_chain_follow,
              mp_chain_flush, mp_chain_tokens, mp_chain_scores, mp_chain_states, mp_chain_drain };
    return &api;
}
