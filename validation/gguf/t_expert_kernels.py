"""Generate routed-expert kernels for the model-free probe.

shader(raw) returns Metal source with the current kernels copied from exactStack, versions of
them with one stage removed, and generated layouts. Every layout keeps 32-wide FP32 sums.
"""
import re

R = "ggml/src/ggml-metal/"


def cut(text, start, end="\n}\n"):
    i = text.index(start)
    return text[i:text.index(end, i) + len(end)]


def swap(text, *pairs):
    for a, b in pairs:
        assert text.count(a) == 1, (text.count(a), a)
        text = text.replace(a, b)
    return text


HEAD = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
struct block_q4_K { union { struct { half d; half dmin; }; half2 dm; }; uchar scales[12]; uchar qs[128]; };
struct block_iq4_xs { half d; ushort scales_h; uchar scales_l[4]; uchar qs[128]; };
// Only named in a branch that IQ4_XS never takes.
static inline void dequantize_q4_K(device const block_q4_K *, short, thread half4x4 & reg) { reg = half4x4(0.h); }
static inline uchar2 get_scale_min_k4_just2(int j, int k, device const uchar * q) {
    return j < 4 ? uchar2{uchar(q[j+0+k] & 63), uchar(q[j+4+k] & 63)}
                 : uchar2{uchar((q[j+4+k] & 0xF) | ((q[j-4+k] & 0xc0) >> 2)), uchar((q[j+4+k] >> 4) | ((q[j-0+k] & 0xc0) >> 2))};
}
"""


def generated(name, kind, rows=64, cols=64, step=32, threads=128, block=16, pieces=None, joined=0, drain=0, dec="", twice=0, pre=0, acc="float", elem="half", q8=0, skip="", act="prepared", zero=True):
    """One layout. rows x cols products per threadgroup, summed in steps of `step` inputs."""
    glu = kind == "glu"
    P = pieces or (1 if joined else 2 if glu else 1)
    M = cols//P                          # columns of one product
    H = M//2 if joined else M            # joined: half of each product is gate, half up
    outer, SL = step, 32 if twice else step     # SL: inputs of one product
    U, V = cols*step//16//threads, rows*step//8//threads
    assert U >= 1 and V >= 1 and rows*step//8 >= threads and (cols <= threads or cols*step//16//threads >= 4), name
    if q8: elem, acc = "int8_t", "int"
    each = lambda f, sep="\n": sep.join(f(p, r) for p in range(P) for r in range(rows//block))
    mem = max((cols + rows)*step*2, (drain or rows)*M*4)
    span = cols//2 if glu else cols      # output columns per threadgroup
    first = f"tg.y*{span}"
    weight_row = f"int(t)*{U}/{step//16}"
    src = (f"(wr%{2*H} < {H} ? gate : up)" if glu else "gate")
    colx = (f"wr/{M}*{H} + wr%{H}" if joined else f"wr%{M}") if glu else "wr"
    q = "block_iq4_xs" if glu else "block_q4_K"
    groups = max(1, U*16//32)
    if glu:
        decode = f"""
        const device block_iq4_xs * b = src + k/256;
        if (k%256 == 0) {{
            lows = uint(b->scales_l[0]) | (uint(b->scales_l[1]) << 8) | (uint(b->scales_l[2]) << 16) | (uint(b->scales_l[3]) << 24);
            highs = uint(b->scales_h); scale = float(b->d);
        }}
        half2x4 lo[{U}], hi[{U}];
        FOR_UNROLL (int u = 0; u < {U}; ++u) {{
            const int inner = (int(t)*{U} + u)%{step//16}, g = k/32%8 + inner/2;
            const float d = scale*(int(((lows >> (4*(inner/2))) & 15u) | (((highs >> (2*(inner/2))) & 3u) << 4)) - 32);
            const device uchar * codes = b->qs + 16*g + 8*(inner%2);
            {"const device uint * cw = (const device uint *)codes; const uint2 cq = uint2(cw[0], cw[1]); const uchar4 cb[2] = {as_type<uchar4>(cq.x), as_type<uchar4>(cq.y)};" if "w" in dec else ""}
            FOR_UNROLL (short j = 0; j < 8; ++j) {{
                const float2 v = d*float2({"mp_iq4_halves" if "h" in dec else "mp_iq4_floats" if "f" in dec else "mp_iq4_pairs"}[{"cb[j/4][j%4]" if "w" in dec else "codes[j]"}]);
                lo[u][j/4][j%4] = half(v.x); hi[u][j/4][j%4] = half(v.y);
            }}
        }}
        lows >>= {4*step//32}; highs >>= {2*step//32};"""
        put = f"""
        FOR_UNROLL (int u = 0; u < {U}; ++u) {{
            const int inner = (int(t)*{U} + u)%{step//16};
            threadgroup half * o = weights + wr*{step} + inner/2*32 + inner%2*8;
            *(threadgroup half2x4 *)o = lo[u]; *(threadgroup half2x4 *)(o + 16) = hi[u];
        }}"""
    else:
        decode = f"""
        const device block_q4_K * b = src + k/256;
        half4x4 lo[{U}];
        FOR_UNROLL (int u = 0; u < {U}; ++u) {{
            const int inner = (int(t)*{U} + u)%{step//16}, g = k/32%8 + inner/2;
            const uchar2 sc = get_scale_min_k4_just2(g & ~1, g & 1, b->scales);
            const float d = (g & 1) ? b->d / 16.h : b->d;
            const float gain = d*sc.x, bias = float(b->dmin)*sc.y;
            const uint mask = (g & 1) ? 0xf0f0f0f0u : 0x0f0f0f0fu;
            const device uint * words = (const device uint *)(b->qs + 32*(g/2) + 16*(inner%2));
            FOR_UNROLL (short v = 0; v < 4; ++v) lo[u][v] = half4(gain*float4(as_type<uchar4>(words[v] & mask)) - bias);
        }}"""
        put = f"""
        FOR_UNROLL (int u = 0; u < {U}; ++u) *(threadgroup half4x4 *)(weights + wr*{step} + (int(t)*{U} + u)%{step//16}*16) = lo[u];"""
    if q8:
        if glu:
            decode = decode.replace("half2x4 lo[", "char4 lo[").replace(f"hi[{U}];", f"hi[{U}][2];").replace(f"lo[{U}],", f"lo[{U}][2],")
            decode = decode.replace("const float d = scale*(", "const float d = inv*scale*(")
            decode = decode.replace("const float2 v = d*float2(mp_iq4_pairs[codes[j]]);", "const float2 v = rint(d*float2(mp_iq4_pairs[codes[j]]));")
            decode = decode.replace("= half(v.x)", "= char(v.x)").replace("= half(v.y)", "= char(v.y)")
            put = f"""
        FOR_UNROLL (int u = 0; u < {U}; ++u) {{
            const int inner = (int(t)*{U} + u)%{step//16};
            threadgroup char4 * o = (threadgroup char4 *)(weights + wr*{step} + inner/2*32 + inner%2*8);
            o[0] = lo[u][0]; o[1] = lo[u][1]; o[4] = hi[u][0]; o[5] = hi[u][1];
        }}"""
        else:
            decode = decode.replace(f"half4x4 lo[{U}];", f"char4 lo[{U}][4];").replace("const float gain = d*sc.x, bias = float(b->dmin)*sc.y;", "const float gain = inv*d*sc.x, bias = inv*float(b->dmin)*sc.y;")
            decode = decode.replace("half4(gain*float4(as_type<uchar4>(words[v] & mask)) - bias)", "char4(rint(gain*float4(as_type<uchar4>(words[v] & mask)) - bias))")
            put = f"""
        FOR_UNROLL (int u = 0; u < {U}; ++u) {{ threadgroup char4 * o = (threadgroup char4 *)(weights + wr*{step} + (int(t)*{U} + u)%{step//16}*16); FOR_UNROLL (int v = 0; v < 4; ++v) o[v] = lo[u][v]; }}"""
    if q8 and "i" in dec:
        # Two weights per 32-bit multiply, 8 fraction bits, rounded and packed with masks.
        # For IQ4_XS the bytes come out as columns 0,1,16,17,2,3,18,19..., so inputs use that order too.
        if glu:
            i, j = decode.index("            FOR_UNROLL (short j"), decode.index("        lows >>=")
            decode = decode[:i] + """            const uint m = uint(int(rint(256*d)));
            const uchar4 cb[2] = {as_type<uchar4>(((const device uint *)codes)[0]), as_type<uchar4>(((const device uint *)codes)[1])};
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                const uint a = mp_iq4_wide[cb[j/2][j%2*2]]*m + 0x00800080u, b = mp_iq4_wide[cb[j/2][j%2*2 + 1]]*m + 0x00800080u;
                lo[u][j] = ((a >> 8) & 0x00ff00ffu) | (b & 0xff00ff00u);
            }
        }
""" + decode[j:]
            decode = re.sub(r"char4 lo\[(\d+)\]\[2\], hi\[\d+\]\[2\];", r"uint4 lo[\1];", decode)
        else:
            i = decode.index("            const float d = (g & 1)")
            decode = decode[:i] + f"""            const uint m = uint(int(rint(256*inv*float(b->d)*sc.x))), z = uint(0x00800080 - int(rint(256*inv*float(b->dmin)*sc.y))*0x00010001);
            const uint4 w = *(const device packed_uint4 *)(b->qs + 32*(g/2) + 16*(inner%2)) >> (4*(g & 1));
            const uint4 a = (w & 0x000f000fu)*m + z, c = ((w >> 8) & 0x000f000fu)*m + z;
            lo[u] = ((a >> 8) & 0x00ff00ffu) | (c & 0xff00ff00u);
        }}"""
            decode = re.sub(r"char4 lo\[(\d+)\]\[4\];", r"uint4 lo[\1];", decode)
        put = f"""
        FOR_UNROLL (int u = 0; u < {U}; ++u) *(threadgroup uint4 *)(weights + wr*{step} + (int(t)*{U} + u)%{step//16}*16) = lo[u];"""
    if pre:
        assert step == 32 and U == 1
        n = 2 if glu else 4
        late = f"""
        const device {q} * nb = src + (k + 32)/256;
        if (k + 32 < args.ne00) {{ const device uint * nw = (const device uint *)(nb->qs + {"16*((k + 32)/32%8) + 8*(int(t)%2)" if glu else "32*((k + 32)/32%8/2) + 16*(int(t)%2)"}); FOR_UNROLL (int i = 0; i < {n}; ++i) raw[i] = nw[i]; }}"""
        if glu:
            decode = decode.replace("const device uchar * codes = b->qs + 16*g + 8*(inner%2);", "const uchar4 codes[2] = {as_type<uchar4>(raw[0]), as_type<uchar4>(raw[1])};").replace("codes[j]", "codes[j/4][j%4]")
        else:
            decode = decode.replace("const device uint * words = (const device uint *)(b->qs + 32*(g/2) + 16*(inner%2));", "thread const uint * words = raw;")
    if "w" in skip: decode, put = "", ""
    if glu:
        address = f"""
    const int entry = ids[offset + min(uint(tr), count - 1)];
    const device half * act = (const device half *)src1 + ulong(entry/args.ne20)*(args.nb12/4);"""
    else:
        address = f"""
    const device half * act = (const device half *)src1 + ulong(offset + min(uint(tr), count - 1))*args.ne00;"""
    take = f"""
        half2x4 x[{V}];
        FOR_UNROLL (int v = 0; v < {V}; ++v) x[v] = *(const device half2x4 *)(act + k + 8*((int(t)*{V} + v)%{step//8}));"""
    give = f"""
        FOR_UNROLL (int v = 0; v < {V}; ++v) *(threadgroup half2x4 *)(tokens + tr*{step} + 8*((int(t)*{V} + v)%{step//8})) = x[v];"""
    if q8:
        address = address.replace("device half", "device char").replace("(args.nb12/4)", "args.ne00")
        take = take.replace("half2x4", "uint2"); give = give.replace("half2x4", "uint2")
        R = V//(step//8)     # rows of inputs per thread
        if R > 1:
            ptr = "src1 + ulong(ids[offset + min(uint(tr + i), count - 1)]/args.ne20)*args.ne00" if glu else "src1 + ulong(offset + min(uint(tr + i), count - 1))*args.ne00"
            address = f"""
    const device char * act[{R}];
    FOR_UNROLL (int i = 0; i < {R}; ++i) act[i] = (const device char *){ptr};"""
            take = take.replace("act + k", f"act[v/{step//8}] + k"); give = give.replace(f"tr*{step}", f"(tr + v/{step//8})*{step}")
    if pre:
        late += take.replace("half2x4 x[", "half2x4 y[").replace("x[v] =", "y[v] =").replace("act + k", "act + k + 32").replace("\n        FOR", "\n        if (k + 32 < args.ne00) FOR") + f"\n        FOR_UNROLL (int v = 0; v < {V}; ++v) x[v] = y[v];"
        begin = f"""
    uint raw[{n}]; half2x4 x[{V}];
    {{ const device uint * nw = (const device uint *)(src->qs + {8 if glu else 16}*(int(t)%2)); FOR_UNROLL (int i = 0; i < {n}; ++i) raw[i] = nw[i]; }}
    FOR_UNROLL (int v = 0; v < {V}; ++v) x[v] = *(const device half2x4 *)(act + 8*((int(t)*{V} + v)%{step//8}));"""
        if pre == 1: give += late
        take = ""
    else: begin = ""
    if "a" in skip: take, give = "", ""
    guard = lambda r: f"if (count > {r*block}) " if r else ""
    run = "" if "m" in skip else each(lambda p, r: f"        {guard(r)}mm.run(a{r}, w{p}, s{p}_{r});")
    G = threads//32
    x4 = M//4
    per = threads//x4
    if joined:
        x4 = H//4
        per = threads//x4
        fuse, outs = "", range(P)
        store = f"""const float4 g = float4(*(threadgroup {acc}4 *)(result + r*{M} + x)), u = float4(*(threadgroup {acc}4 *)(result + r*{M} + x + {H}));
            *(device half4 *)((device half *)dst + ulong(offset + r)*args.ne0 + first + x + PIECE) = half4((g/(1.0f + exp(-g)))*u);"""
    elif glu:
        assert P == 2
        fuse = "\n".join(f"""    {guard(r)}FOR_UNROLL (ushort i = 0; i < s0_{r}.get_capacity(); ++i) {{ const float g = s0_{r}[i]; s0_{r}[i] = (g/(1.0f + exp(-g)))*s1_{r}[i]; }}""" for r in range(rows//block))
        outs = [0]
        store = f"""*(device half4 *)((device half *)dst + ulong(offset + r)*args.ne0 + first + x) = half4(*(threadgroup float4 *)(result + r*{M} + x));"""
    else:
        fuse, outs = "", range(P)
        store = f"""const int id = ids[offset + r]; const ulong row = ulong(id/args.ne20)*args.ne1 + id%args.ne20;
            *(device packed_float4 *)(dst + row*args.ne0 + first + x + PIECE) = float4(*(threadgroup {acc}4 *)(result + r*{M} + x));"""
    if q8 and glu:
        store = store.replace("const float4 g = float4(", "const float xr = xs[ids[offset + r]/args.ne20]; const float4 g = xr*float4(*(device const packed_float4 *)(ws + expert*1024 + first + x + PIECE))*float4(").replace(", u = float4(", ", u = xr*float4(*(device const packed_float4 *)(ws + expert*1024 + 512 + first + x + PIECE))*float4(")
    elif q8:
        store = store.replace("= float4(*(threadgroup", "= xs[offset + r]*float4(*(device const packed_float4 *)(ws + expert*2048 + first + x + PIECE))*float4(*(threadgroup")
    if "o" in skip: store = "if (count > 9999) { " + store + " }"
    D = drain or rows   # rows stored through threadgroup memory at once
    assert D % block == 0 and D % per == 0 or D == rows
    finish = "".join(f"""
    threadgroup_barrier(mem_flags::mem_threadgroup);
""" + "\n".join(f"    {guard(r)}s{p}_{r}.store(tensor(result + {(r*block - z)*M}, dextents<int, 2>({M}, {block})));" for r in range(z//block, (z + D)//block)) + f"""
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = {z} + t/{x4}; r < min(count, {z + D}u); r += {per}) {{
        const int x = (t%{x4})*4;
        {store.replace("PIECE", str(p*H)).replace("result + r*", f"result + (r - {z})*")}
    }}""" for p in outs for z in range(0, rows, D))
    slices = step//SL
    run = "\n".join(run.replace("w{p}", "") if False else re.sub(r"mm\.run\(a(\d+), w(\d+)", rf"mm.run(a\1_{z}, w\2_{z}", run) for z in range(slices))
    tiles = " ".join([f"auto w{p}_{z} = tensor(weights + {p*M*step + z*SL}, dextents<int, 2>({SL}, {M}), array<int, 2>({{1, {step}}}));" if slices > 1 else f"auto w{p}_{z} = Tile(weights + {p*M*step}, dextents<int, 2>({SL}, {M}));" for p in range(P) for z in range(slices)]
        + [f"auto a{r}_{z} = tensor(tokens + {r*block*step + z*SL}, dextents<int, 2>({SL}, {block}), array<int, 2>({{1, {step}}}));" if slices > 1 else f"auto a{r}_{z} = Tile(tokens + {r*block*step}, dextents<int, 2>({SL}, {block}));" for r in range(rows//block) for z in range(slices)])
    row = f"{first} + {colx}" if not glu else f"(wr%{2*H} < {H} ? 0 : 512) + {first} + {colx}"
    q8scale = f"\n    const float inv = 1/ws[expert*{1024 if glu else 2048} + {row}];" if q8 else ""
    return f"""
// {name}: threadgroup memory {mem}, grid columns {span}
kernel void {name}(constant Args & args [[buffer(0)]], device const char * gate [[buffer(1)]], device const char * src1 [[buffer(2)]],
        device const uint * routes [[buffer(3)]], device const int * ids [[buffer(4)]], device float * dst [[buffer(5)]],
        device const char * up [[buffer(6)]],{" device const float * ws [[buffer(7)]], device const float * xs [[buffer(8)]]," if q8 else ""} threadgroup char * shmem [[threadgroup(0)]],
        uint3 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {{
    if (tg.x >= routes[0]) return;
    const device uint * d = routes + 1 + 3*tg.x;
    const uint expert = d[0], offset = d[1], count = d[2];
    const int first = {first};
    const int wr = {weight_row}, tr = int(t)*{V}/{step//8};
    const device {q} * src = (const device {q} *)({src} + expert*args.nb02 + (first + {colx})*args.nb01);{address}
    threadgroup {elem} * weights = (threadgroup {elem} *)shmem, * tokens = weights + {cols*step};
    threadgroup {acc} * result = (threadgroup {acc} *)shmem;
    using Tile = tensor<threadgroup {elem}, dextents<int, 2>, tensor_inline>;
    {tiles}
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor({block}, {M}, {SL}, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<{G}>> mm;
{each(lambda p, r: f"    auto s{p}_{r} = mm.get_destination_cooperative_tensor<decltype(a0_0), decltype(w0_0), {acc}>();" + (f" FOR_UNROLL (ushort i = 0; i < s{p}_{r}.get_capacity(); ++i) s{p}_{r}[i] = 0;" if zero else ""))}
    uint lows = 0, highs = 0; float scale = 0;{begin}{q8scale}
    for (int k = 0; k < args.ne00; k += {step}) {{{decode}{take}
        threadgroup_barrier(mem_flags::mem_threadgroup);{put}{give}
        threadgroup_barrier(mem_flags::mem_threadgroup);
{run}{late if pre == 2 else ""}
    }}
{fuse}{finish}
}}
"""


REDUCE = """
struct ReduceArgs { int ne00, ne02; };
constant int FC_moe_reduce_n_expert_used = 8;
@CURRENT@
// Four columns per thread, same order of sums.
kernel void reduce4(constant ReduceArgs & args, device const float * experts, device const float * weights, device float * dst,
        uint3 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]], uint3 n [[threads_per_threadgroup]]) {
    const uint token = tg.x, col = (tg.y*n.x + t)*4;
    if (int(col) >= args.ne00) return;
    device const float * w = weights + token*8;
    device const float * x = experts + ulong(token)*8*args.ne00 + col;
    float4 sum = 0;
    FOR_UNROLL (int e = 0; e < 8; ++e) sum += *(device const float4 *)(x + e*args.ne00)*w[e];
    *(device float4 *)(dst + ulong(token)*args.ne00 + col) = sum;
}
// One SIMD group per token and 512 columns.
kernel void reduce16(constant ReduceArgs & args, device const float * experts, device const float * weights, device float * dst,
        uint3 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]], uint3 n [[threads_per_threadgroup]]) {
    const uint token = tg.x, col = (tg.y*n.x + t)*16;
    if (int(col) >= args.ne00) return;
    device const float * w = weights + token*8;
    device const float * x = experts + ulong(token)*8*args.ne00 + col;
    float4x4 sum = float4x4(0);
    FOR_UNROLL (int e = 0; e < 8; ++e) {
        const float4x4 v = *(device const float4x4 *)(x + e*args.ne00);
        const float g = w[e];
        FOR_UNROLL (int i = 0; i < 4; ++i) sum[i] += v[i]*g;
    }
    *(device float4x4 *)(dst + ulong(token)*args.ne00 + col) = sum;
}
"""


ARGS = """struct Args { int ne00, ne02; ulong nb01, nb02, nb03; int ne11; ulong nb10, nb11, nb12, nb13; int ne20, ne0, ne1; short r2, r3; int tile_width; };
"""


def removed(body, name, what):
    """Current kernel with one stage taken out, to see what that stage costs."""
    old = re.search(r"kernel void (\w+)\(", body)[1]
    body = body.replace("kernel void " + old + "(", "kernel void " + name + "(")
    glu = "device const char * gate," in body
    if "+" in what:
        for w in what.split("+"):
            body = removed(body, name, w)
        return body
    if what == "decode":     # still stores a full weight tile
        if glu:
            i = body.index("const device uchar * codes"); j = body.index("threadgroup_barrier", i)
            body = body[:i] + "half2x4 low = half2x4(half(tiitg)*half(d)), high = low;\n" + body[j:]
        else:
            i = body.index("S0_4x4 pack;"); j = body.index("threadgroup_barrier", i)
            body = body[:i] + "S0_4x4 pack = S0_4x4(half(tiitg));\n" + body[j:]
    if what == "matmul":
        body = re.sub(r"(?m)^( *(?:if \(count > \d+\) )?mm\.run\(.*)$", r"", body)
    if what == "tokens":     # keep the work, always read the same row
        body = re.sub(r"act\[i\] = .*?;", "act[i] = (const device half *)src1 + 8*(tiitg%4);", body)
    if what == "notokens":
        body = re.sub(r"const auto (lo|hi) = .*?;", r"const half2x4 \1 = half2x4(half(tiitg));", body)
    if what == "weights":    # same expert everywhere
        body = body.replace("expert*args.nb02 + col*args.nb01", "0*expert*args.nb02 + (tiitg/2)*args.nb01")
    if what == "output":
        body = re.sub(r"(\*\(device (?:half4|packed_float4) \*\)\(y ?\+ ?x\) = )", r"if (count > 9999) \1", body)
    return body


ROUND = """
// INT8 inputs, one scale per row. One SIMD group per row.
template<typename T, int K>
kernel void round_rows(device const T * x [[buffer(0)]], device char4 * out [[buffer(1)]], device float * scales [[buffer(2)]],
        uint r [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    x += ulong(r)*(K/4); out += ulong(r)*(K/4);
    float top = 0;
    for (int k = lane; k < K/4; k += 32) { const float4 v = abs(float4(x[k])); top = max(top, max(max(v.x, v.y), max(v.z, v.w))); }
    top = simd_max(top);
    const float scale = top > 0 ? top/127 : 1, inv = 1/scale;
    if (lane == 0) scales[r] = scale;
    for (int k = lane; k < K/4; k += 32) out[k] = char4(rint(float4(x[k])*inv));
}
// Same, in the byte order that the packed IQ4_XS unpacking produces.
kernel void round_p(device const float2 * x [[buffer(0)]], device char4 * out [[buffer(1)]], device float * scales [[buffer(2)]],
        uint r [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    x += ulong(r)*1024; out += ulong(r)*512;
    float top = 0;
    #define TAKE(k) float4(x[(k)/8*16 + (k)%8/4*4 + (k)%4], x[(k)/8*16 + (k)%8/4*4 + (k)%4 + 8])
    for (int k = lane; k < 512; k += 32) { const float4 v = abs(TAKE(k)); top = max(top, max(max(v.x, v.y), max(v.z, v.w))); }
    top = simd_max(top);
    const float scale = top > 0 ? top/127 : 1, inv = 1/scale;
    if (lane == 0) scales[r] = scale;
    for (int k = lane; k < 512; k += 32) out[k] = char4(rint(TAKE(k)*inv));
}
typedef decltype(round_rows<float4, 2048>) round_x_t;
typedef decltype(round_rows<half4, 512>) round_g_t;
template [[host_name("round_x")]] kernel round_x_t round_rows<float4, 2048>;
template [[host_name("round_g")]] kernel round_g_t round_rows<half4, 512>;
// Row scales, computed once per model. dst holds count rows per expert at the given offset.
kernel void scales_iq4(device const block_iq4_xs * w [[buffer(0)]], device float * out [[buffer(1)]], constant int4 & a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float top = 0;
    for (int n = 0; n < 8; ++n) {
        device const block_iq4_xs & b = w[i*8 + n];
        for (int g = 0; g < 8; ++g) {
            const int s = int(((b.scales_l[g/2] >> (4*(g & 1))) & 15) | (((b.scales_h >> (2*g)) & 3) << 4)) - 32;
            for (int j = 0; j < 16; ++j) { const float2 v = abs(float(b.d)*s*float2(mp_iq4_pairs[b.qs[16*g + j]])); top = max(top, max(v.x, v.y)); }
        }
    }
    out[i/512*1024 + a.x + i%512] = top > 0 ? top/127 : 1;
}
kernel void scales_q4(device const block_q4_K * w [[buffer(0)]], device float * out [[buffer(1)]], constant int4 & a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float top = 0;
    for (int n = 0; n < 2; ++n) {
        device const block_q4_K & b = w[i*2 + n];
        for (int g = 0; g < 8; ++g) {
            const uchar2 sc = get_scale_min_k4_just2(g & ~1, g & 1, b.scales);
            for (int j = 0; j < 32; ++j) top = max(top, abs(float(b.d)*sc.x*((b.qs[32*(g/2) + j] >> (4*(g & 1))) & 15) - float(b.dmin)*sc.y));
        }
    }
    out[i] = top > 0 ? top/127 : 1;
}
"""


DROPS = ("matmul", "tokens", "notokens", "weights", "output", "decode", "matmul+decode", "matmul+notokens", "matmul+decode+notokens", "decode+notokens")


def shader(raw, layouts):
    tensor, mm = raw["kernels/mul_mm_tensor.metal"], raw["kernels/mul_mm.metal"]
    table = cut(tensor, "constexpr constant static char2 mp_iq4_pairs", ";\n")
    glu = cut(tensor, "kernel void kernel_mp_compact_prepared(").replace("ggml_metal_kargs_mul_mm_id", "Args")
    down = cut(tensor, "kernel void kernel_mp_compact_down(").replace("ggml_metal_kargs_mul_mm_id", "Args")
    stage = cut(tensor, "kernel void kernel_mp_stage(")
    head = "struct MapArgs { int ne10, ne11; ulong nb11, nb12; int ne21, ne20; ulong nb21; int tile_width; };\n"
    maps = ""
    text = cut(mm, "kernel void kernel_mul_mm_id_map0(", "\n    #undef MP_TILE").replace("\n    #undef MP_TILE", "\n    }\n}\n")
    text = text.replace("ggml_metal_kargs_mul_mm_id_map0", "MapArgs").replace("args.tile_width == 64", "true").replace("uint(FC_mul_mm_id_map0_ne02)", "256u")
    text = text.replace("ne20;", "NE20;") if False else re.sub(r"\bne20\b", "8", text.replace("args.ne20", "8"))
    text = text.replace("#undef MP_PARALLEL", "")
    for width in (64, 96, 128, 256):
        maps += "#undef MP_TILE\n#undef MP_PARALLEL\n" + text.replace("kernel_mul_mm_id_map0", f"map{width}").replace("#define MP_TILE 64", f"#define MP_TILE {width}")
    codes = re.findall(r"char2\((-?\d+),(-?\d+)\)", table)
    assert len(codes) == 256
    for kind, label in (("half2", "halves"), ("float2", "floats")):
        table += f"constexpr constant static {kind} mp_iq4_{label}[256] = {{" + ",".join(f"{kind}({a},{b})" for a, b in codes) + "};\n"
    table += "constexpr constant static uint mp_iq4_wide[256] = {" + ",".join(f"{((int(b) << 16) + int(a)) & 0xffffffff}u" for a, b in codes) + "};\n"
    reduce = REDUCE.replace("@CURRENT@", cut(raw["kernels/argsort.metal"], "kernel void kernel_moe_reduce_f32(").replace("ggml_metal_kargs_moe_reduce", "ReduceArgs"))
    drops = "".join(removed(body, f"{tag}_no_{w}".replace("+", "_"), w) for tag, body in (("glu", glu), ("down", down)) for w in DROPS)
    made = [generated(**x) for x in layouts]
    extra = busy_shader() + "".join(rest(m, x["name"]) for m, x in zip(made, layouts)) if len(layouts) == 2 else ""   # only the set "busy"
    return HEAD + ARGS + head + table + ROUND + maps + stage + reduce + glu + down + drops + "".join(made) + extra


def plan(configs, memory={}, reduce={}):
    """Turn {name: (map width, glu, down)} into layouts and probe lines. A string names a copied kernel."""
    layouts, lines = {}, []
    for name, (width, glu, down) in configs.items():
        got = []
        for kind, x in (("glu", glu), ("down", down)):
            if isinstance(x, str):
                got.append((x, 32 if kind == "glu" else 64, memory.get(name, 16384), 128))
                continue
            x = dict(x)
            if kind == "glu" and x.pop("plain", 0): x["fuse"] = "memory"
            key = kind + "_" + "_".join(f"{a}{b}" for a, b in sorted(x.items()))
            layouts[key] = dict(name=key, kind=kind, **x)
            rows, cols, step = x.get("rows", 64), x.get("cols", 64), x.get("step", 32)
            pieces = x.get("pieces") or (1 if x.get("joined") else 2 if kind == "glu" else 1)
            mem = max((cols + rows)*step*2, (x.get("drain") or rows)*(cols//pieces)*4, memory.get(name, 0))
            got.append((key, cols//2 if kind == "glu" else cols, (mem + 15)//16*16, x.get("threads", 128)))
        (g, gc, gm, gt), (d, dc, dm, dt) = got
        lines.append(f"{name} map{width} {g} {gc} {d} {dc} {gm} {dm} {width} {gt} {dt} {reduce.get(name, 'kernel_moe_reduce_f32 1')}")
    return list(layouts.values()), "\n".join(lines) + "\n"


GLU, DOWN = "kernel_mp_compact_prepared", "kernel_mp_compact_down"


def stages():
    c = {"current": (64, GLU, DOWN)}
    for w in ("matmul", "tokens", "notokens", "weights", "output"):
        c["no_" + w] = (64, "glu_no_" + w, "down_no_" + w)
    c["copy"] = (64, {}, {})
    c["copy_nothing"] = (64, dict(skip="wao"), dict(skip="wao"))
    c["copy_noweights"] = (64, dict(skip="w"), dict(skip="w"))
    c["copy_noinputs"] = (64, dict(skip="a"), dict(skip="a"))
    c["cols128"] = (64, dict(cols=128), dict(cols=128, pieces=2))
    c["step64"] = (64, dict(step=64), dict(step=64))
    c["block32"] = (64, dict(block=32), dict(block=32))
    c["rows128"] = (128, dict(rows=128), dict(rows=128))
    return plan(c)


def memory():
    c, m = {"current": (64, GLU, DOWN)}, {}
    for kb in (18, 20, 24, 28, 32):
        c[f"current_{kb}k"] = (64, GLU, DOWN); m[f"current_{kb}k"] = kb*1024
    for kb in (8, 12, 16, 24):
        c[f"copy_{kb}k"] = (64, {}, {}); m[f"copy_{kb}k"] = kb*1024
    c["cols128_24k"] = (64, dict(cols=128), dict(cols=128, pieces=2)); m["cols128_24k"] = 24576
    for name, x in dict(m64=dict(cols=128), b32=dict(block=32), b32m64=dict(block=32, cols=128), t256=dict(rows=128, cols=128, threads=256), t256b32=dict(rows=128, cols=128, threads=256, block=32)).items():
        w = 128 if x.get("rows") else 64
        c["nothing_" + name] = (w, dict(x, skip="wao"), dict(x, skip="wao", pieces=x.get("cols", 64)//64))
    c["t256"] = (128, dict(rows=128, cols=128, threads=256), dict(rows=128, cols=128, threads=256, pieces=2))
    return plan(c, m)


def joined():
    c = {"current": (64, GLU, DOWN)}
    for w in DROPS[5:]:
        w = w.replace("+", "_")
        c["no_" + w] = (64, "glu_no_" + w, "down_no_" + w)
    j = dict(joined=1)
    c["joined"] = (64, j, {})
    c["joined128"] = (64, dict(j, cols=128, pieces=2), dict(cols=128, pieces=2))
    c["joined_m128"] = (64, dict(j, cols=128), dict(cols=128))
    c["rows128_b32"] = (128, dict(j, rows=128, block=32), dict(rows=128, block=32))
    c["rows128_b64"] = (128, dict(j, rows=128, block=64), dict(rows=128, block=64))
    c["rows64_b64"] = (64, dict(j, block=64), dict(block=64))
    c["rows64_b8"] = (64, dict(j, block=8), dict(block=8))
    c["rows32"] = (64, dict(j, zero=False), dict(zero=False))
    for name, x in dict(m128=dict(cols=128), b8=dict(block=8), b32m128=dict(block=32, cols=128)).items():
        c["nothing_" + name] = (64, dict(x, joined=1, skip="wao"), dict(x, skip="wao"))
    c["joined_noz"] = c.pop("rows32")
    return plan(c)


def drained():
    c = {"current": (64, GLU, DOWN)}
    j = dict(joined=1)
    c["joined_d32"] = (64, dict(j, drain=32), dict(drain=32))
    c["joined128_d32"] = (64, dict(j, cols=128, pieces=2, drain=32), dict(cols=128, pieces=2, drain=32))
    for rows, block, d in ((128, 32, 64), (128, 64, 64), (128, 32, 32), (96, 32, 32), (96, 32, 96), (96, 16, 48), (96, 48, 48)):
        x = dict(rows=rows, block=block, drain=d)
        c[f"rows{rows}_b{block}_d{d}"] = (rows, dict(j, **x), x)
    return plan(c)


def decode():
    c = {"current": (64, GLU, DOWN)}
    j = dict(joined=1)
    for d in ("", "h", "f", "w", "hw", "fw"):
        c["dec_" + (d or "base")] = (64, dict(j, dec=d) if d else j, DOWN)
    c["twice"] = (64, dict(j, step=64, twice=1), dict(step=64, twice=1))
    c["twice128"] = (64, dict(j, step=64, twice=1, cols=128, pieces=2), dict(step=64, twice=1, cols=128, pieces=2))
    c["threads64"] = (64, dict(j, threads=64), dict(threads=64))
    c["threads32"] = (64, dict(j, threads=64, rows=32), dict(threads=64, rows=32))
    c.pop("threads32")
    return plan(c)


def reduces():
    c, r = {"current": (64, GLU, DOWN)}, {}
    for k, cols in (("reduce4", 4), ("reduce16", 16)):
        for slabs in (1, 2, 4, 8):
            c[f"{k}_s{slabs}"] = c["current"]; r[f"{k}_s{slabs}"] = f"{k} {slabs}"
    c["current_s4"] = c["current"]; r["current_s4"] = "kernel_moe_reduce_f32 4"
    return plan(c, {}, r)


def join(*sets):
    layouts, lines = {}, []
    for f in sets:
        a, b = f()
        layouts.update({x["name"]: x for x in a})
        lines += [x for x in b.splitlines() if x not in lines]
    return list(layouts.values()), "\n".join(lines) + "\n"


def fetch():
    c = {"current": (64, GLU, DOWN)}
    j = dict(joined=1)
    for n in (1, 2):
        c[f"pre{n}"] = (64, dict(j, pre=n), dict(pre=n))
    c["halfsum"] = (64, dict(j, acc="half"), dict(acc="half"))
    c["halfsum_cols128"] = (64, dict(j, acc="half", cols=128, pieces=2), dict(acc="half", cols=128, pieces=2))
    c["halfsum_rows128"] = (128, dict(j, acc="half", rows=128, drain=64), dict(acc="half", rows=128, drain=64))
    c["halfsum_rows128_b32"] = (128, dict(j, acc="half", rows=128, block=32, drain=64), dict(acc="half", rows=128, block=32, drain=64))
    n = dict(skip="wao")
    c["nothing"] = (64, dict(j, **n), n)
    c["nothing_halfsum"] = (64, dict(j, acc="half", **n), dict(acc="half", **n))
    for step in (32, 64):
        i = dict(n, elem="int8_t", acc="int", step=step)
        c[f"nothing_int8_s{step}"] = (64, dict(j, **i), i)
        c[f"nothing_int8_s{step}_b32"] = (64, dict(j, block=32, **i), dict(i, block=32))
    i = dict(n, elem="int8_t", acc="int", step=64, block=64)
    c["nothing_int8_s64_b64"] = (64, dict(j, **i), i)
    c["nothing_int8_s64_r128_b64"] = (128, dict(j, rows=128, drain=64, **i), dict(i, rows=128, drain=64))
    return plan(c)


def int8():
    c = {"current": (64, GLU, DOWN)}
    j = dict(joined=1, q8=1)
    d = dict(q8=1)
    c["q8_glu"] = (64, j, DOWN)
    c["q8"] = (64, j, d)
    for step in (32, 64):
        for cols in (64, 128):
            for block in (16, 32):
                x = dict(step=step, cols=cols, block=block, drain=32 if cols > 64 else 0)
                c[f"q8_s{step}_c{cols}_b{block}"] = (64, dict(j, **x), dict(d, **x))
    x = dict(cols=128, pieces=2)
    c["q8_s32_c64x2"] = (64, dict(j, **x), dict(d, **x))
    c["q8_r128"] = (128, dict(j, rows=128, drain=64), dict(d, rows=128, drain=64))
    c["q8_r128_c128"] = (128, dict(j, rows=128, cols=128, drain=32), dict(d, rows=128, cols=128, drain=32))
    c["q8_c128_noinputs"] = (64, dict(j, cols=128, drain=32, skip="a"), dict(d, cols=128, drain=32, skip="a"))
    c["q8_c128_noweights"] = (64, dict(j, cols=128, drain=32, skip="w"), dict(d, cols=128, drain=32, skip="w"))
    return plan(c)


def packed():
    c = {"current": (64, GLU, DOWN)}
    j = dict(joined=1, q8=1, dec="i")
    d = dict(q8=1, dec="i")
    c["plain"] = (64, dict(joined=1, q8=1), dict(q8=1))
    c["packed"] = (64, j, d)
    c["packed_b32"] = (64, dict(j, block=32), dict(d, block=32))
    c["packed_c128"] = (64, dict(j, cols=128, drain=32, block=32), dict(d, cols=128, drain=32, block=32))
    c["packed_r128"] = (128, dict(j, rows=128, drain=64), dict(d, rows=128, drain=64))
    c["packed_r128_b32"] = (128, dict(j, rows=128, drain=64, block=32), dict(d, rows=128, drain=64, block=32))
    c["packed_r128_c128"] = (128, dict(j, rows=128, cols=128, drain=32, block=32), dict(d, rows=128, cols=128, drain=32, block=32))
    c["packed_r256"] = (256, dict(j, rows=256, drain=64), dict(d, rows=256, drain=64))
    c["packed_r256_b32"] = (256, dict(j, rows=256, drain=64, block=32), dict(d, rows=256, drain=64, block=32))
    c["packed_r256_c128"] = (256, dict(j, rows=256, cols=128, drain=32, block=32), dict(d, rows=256, cols=128, drain=32, block=32))
    c["packed_s64"] = (64, dict(j, step=64, block=32), dict(d, step=64, block=32))
    c["packed_noweights"] = (64, dict(j, skip="w"), dict(d, skip="w"))
    c["packed_r128_noweights"] = (128, dict(j, rows=128, drain=64, skip="w"), dict(d, rows=128, drain=64, skip="w"))
    return plan(c)


def packed2():
    c = {"current": (64, GLU, DOWN)}
    j = dict(joined=1, q8=1, dec="i")
    d = dict(q8=1, dec="i")
    b = dict(cols=128, drain=32, block=32)
    c["packed_c128"] = (64, dict(j, **b), dict(d, **b))
    c["c128_b16"] = (64, dict(j, **dict(b, block=16)), dict(d, **dict(b, block=16)))
    c["c128_b16_d16"] = (64, dict(j, **dict(b, block=16, drain=16)), dict(d, **dict(b, block=16, drain=16)))
    c["c128x2"] = (64, dict(j, pieces=2, **b), dict(d, pieces=2, **b))
    c["c256_b16_d16"] = (64, dict(j, cols=256, block=16, drain=16), dict(d, cols=256, block=16, drain=16))
    c["c256x2_b32"] = (64, dict(j, cols=256, block=32, drain=32, pieces=2), dict(d, cols=256, block=32, drain=32, pieces=2))
    c["c128_s64"] = (64, dict(j, step=64, **b), dict(d, step=64, **b))
    c["c128_noweights"] = (64, dict(j, skip="w", **b), dict(d, skip="w", **b))
    c["c128_nomul"] = (64, dict(j, skip="m", **b), dict(d, skip="m", **b))
    return plan(c)


def long():
    """INT8 tiles for larger prompt chunks, which give each expert more rows."""
    c = {"current": (64, GLU, DOWN)}
    j = dict(joined=1, q8=1, dec="i", drain=32)
    d = dict(q8=1, dec="i", drain=32)
    for rows, cols, block in ((64, 128, 16), (128, 64, 16), (128, 64, 32), (128, 128, 16), (128, 128, 32)):
        b = dict(rows=rows, cols=cols, block=block)
        c[f"r{rows}_c{cols}_b{block}"] = (rows, dict(j, **b), dict(d, **b))
    b = dict(rows=128, cols=128, block=16)
    c["r128_c128_noweights"] = (128, dict(j, skip="w", **b), dict(d, skip="w", **b))
    return plan(c)


def busy_shader():
    """Unpack the busiest experts once into INT8 scratch. A: tiles copy weights from it. B: products read it directly."""
    from .build_t_expert_int8 import SHADER
    helpers = SHADER[SHADER.index("constexpr constant static uint mp_x8_pairs"):SHADER.index("// Largest weight of each row")]
    helpers += SHADER[SHADER.index("// 32 weights per thread"):SHADER.index("// Up to 64 rows of one expert")]
    return helpers + r"""
kernel void busy_plan(device const uint * routes [[buffer(0)]], device uint * table [[buffer(1)]], device uint * list [[buffer(2)]],
        constant int4 & a [[buffer(3)]], uint t [[thread_position_in_grid]]) {
    ushort n[256], hist[520];
    for (int i = 0; i < 256; ++i) n[i] = 0;
    for (int i = 0; i < 520; ++i) hist[i] = 0;
    for (uint i = 0; i < routes[0]; ++i) ++n[routes[1 + 3*i]];
    for (int i = 0; i < 256; ++i) ++hist[n[i]];
    int least = 520, total = 0;
    while (least > a.y && total + hist[least - 1] <= a.x) total += hist[--least];
    uint used = 0;
    for (int i = 0; i < 256; ++i) {
        const bool take = n[i] >= least;
        if (take) list[++used] = i;
        table[i] = take ? used : 0;
    }
    list[0] = used;
}
kernel void busy_unpack_glu(device const block_iq4_xs * gate [[buffer(0)]], device const block_iq4_xs * up [[buffer(1)]], device const float * ws [[buffer(2)]],
        device const uint * list [[buffer(3)]], device uint4 * out [[buffer(4)]], uint3 at [[thread_position_in_grid]]) {
    if (at.z >= list[0]) return;
    const uint e = list[1 + at.z], row = at.y/128*64 + at.y%64;
    const bool second = at.y%128 >= 64;
    device const block_iq4_xs * w = (second ? up : gate) + (e*512 + row)*8;
    out[(at.z*1024 + at.y)*128 + at.x] = mp_x8_unpack(w[at.x/16], at.x/2%8, at.x%2, 1/ws[e*1024 + (second ? 512 : 0) + row]);
}
kernel void busy_unpack_down(device const block_q4_K * down [[buffer(0)]], device const float * ws [[buffer(2)]],
        device const uint * list [[buffer(3)]], device uint4 * out [[buffer(4)]], uint3 at [[thread_position_in_grid]]) {
    if (at.z >= list[0]) return;
    const uint e = list[1 + at.z];
    out[(at.z*2048 + at.y)*32 + at.x] = mp_x8_unpack(down[(e*2048 + at.y)*2 + at.x/16], at.x/2%8, at.x%2, 1/ws[e*2048 + at.y]);
}
kernel void busy_gather(device const uint4 * x [[buffer(0)]], device const uint * routes [[buffer(1)]], device const int * ids [[buffer(2)]],
        device const uint * table [[buffer(3)]], device uint4 * out [[buffer(4)]], uint g [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    if (g >= routes[0]) return;
    device const uint * d = routes + 1 + 3*g;
    if (!table[d[0]]) return;
    for (uint r = 0; r < d[2]; ++r) out[(d[1] + r)*128 + t] = x[(ids[d[1] + r]/8)*128 + t];
}
template<int K, bool GLU, bool DIRECT>
kernel void busy_tile(device int8_t * cache [[buffer(1)]], device int8_t * src1 [[buffer(2)]], device const uint * routes [[buffer(3)]],
        device const int * ids [[buffer(4)]], device float * dst [[buffer(5)]], device const float * ws [[buffer(7)]], device const float * xs [[buffer(8)]],
        device const uint * table [[buffer(9)]], threadgroup char * shmem [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    if (tg.x >= routes[0]) return;
    device const uint * d = routes + 1 + 3*tg.x;
    const uint expert = d[0], offset = d[1], count = d[2], slot = table[expert];
    if (!slot) return;
    device int8_t * w = cache + (ulong(slot - 1)*(GLU ? 1024 : 2048) + tg.y*128)*K;
    threadgroup int * result = (threadgroup int *)shmem;
    using DTile = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using TTile = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>;
#define BUSY_DESC(k, mode_) mpp::tensor_ops::matmul2d_descriptor(16, 128, k, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::mode_)
#define BUSY_STORE \
    for (uint h = 0; h < count; h += 32) { \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        auto low = tensor(result, dextents<int, 2>(128, 16)), high = tensor(result + 2048, dextents<int, 2>(128, 16)); \
        if (h == 0) { s0.store(low); s1.store(high); } else { s2.store(low); s3.store(high); } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        constexpr int cols = GLU ? 64 : 128; \
        const int x = t%(cols/4)*4, first = tg.y*cols; \
        for (uint r = t/(cols/4); r < min(count - h, 32u); r += 512/cols) { \
            const uint at = offset + h + r; \
            const int id = ids[at]; \
            if (GLU) { \
                const float xr = xs[id/8]; \
                const float4 g = xr*float4(*(device const packed_float4 *)(ws + expert*1024 + first + x))*float4(*(threadgroup int4 *)(result + r*128 + x)); \
                const float4 u = xr*float4(*(device const packed_float4 *)(ws + expert*1024 + 512 + first + x))*float4(*(threadgroup int4 *)(result + r*128 + 64 + x)); \
                *(device half4 *)((device half *)dst + ulong(at)*512 + first + x) = half4((g/(1.0f + exp(-g)))*u); \
            } else *(device packed_float4 *)(dst + ulong(id)*2048 + first + x) = xs[at]*float4(*(device const packed_float4 *)(ws + expert*2048 + first + x))*float4(*(threadgroup int4 *)(result + r*128 + x)); \
        } \
    }
    if (DIRECT) {
        device int8_t * a = src1 + ulong(offset)*K;
        const auto shape = dextents<int, 2>(K, 16);
        auto W = DTile(w, dextents<int, 2>(K, 128));
        auto a0 = DTile(a, shape), a1 = DTile(a + 16*K, shape), a2 = DTile(a + 32*K, shape), a3 = DTile(a + 48*K, shape);
        mpp::tensor_ops::matmul2d<BUSY_DESC(K, multiply), execution_simdgroups<4>> mm;
        auto s0 = mm.template get_destination_cooperative_tensor<DTile, DTile, int>();
        auto s1 = mm.template get_destination_cooperative_tensor<DTile, DTile, int>();
        auto s2 = mm.template get_destination_cooperative_tensor<DTile, DTile, int>();
        auto s3 = mm.template get_destination_cooperative_tensor<DTile, DTile, int>();
        mm.run(a0, W, s0);
        if (count > 16) mm.run(a1, W, s1);
        if (count > 32) mm.run(a2, W, s2);
        if (count > 48) mm.run(a3, W, s3);
        BUSY_STORE
    } else {
        threadgroup int8_t * weights = (threadgroup int8_t *)shmem, * tokens = weights + 4096;
        const uint row = offset + min(uint(t/2), count - 1);
        device const char * act = (device const char *)src1 + ulong(GLU ? ids[row]/8 : int(row))*K;
        const auto shape = dextents<int, 2>(32, 16);
        auto W = TTile(weights, dextents<int, 2>(32, 128));
        auto a0 = TTile(tokens, shape), a1 = TTile(tokens + 512, shape), a2 = TTile(tokens + 1024, shape), a3 = TTile(tokens + 1536, shape);
        mpp::tensor_ops::matmul2d<BUSY_DESC(32, multiply_accumulate), execution_simdgroups<4>> mm;
        auto s0 = mm.template get_destination_cooperative_tensor<TTile, TTile, int>();
        auto s1 = mm.template get_destination_cooperative_tensor<TTile, TTile, int>();
        auto s2 = mm.template get_destination_cooperative_tensor<TTile, TTile, int>();
        auto s3 = mm.template get_destination_cooperative_tensor<TTile, TTile, int>();
        FOR_UNROLL (ushort i = 0; i < s0.get_capacity(); ++i) { s0[i] = 0; s1[i] = 0; s2[i] = 0; s3[i] = 0; }
        for (int k = 0; k < K; k += 32) {
            const uint4 lo = *(device const uint4 *)(w + t*K + k), hi = *(device const uint4 *)(w + t*K + k + 16);
            const uint4 x = *(device const uint4 *)(act + k + 16*(t%2));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup uint4 * o = (threadgroup uint4 *)(weights + t*32);
            o[0] = lo; o[1] = hi;
            *(threadgroup uint4 *)(tokens + t*16) = x;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm.run(a0, W, s0);
            if (count > 16) mm.run(a1, W, s1);
            if (count > 32) mm.run(a2, W, s2);
            if (count > 48) mm.run(a3, W, s3);
        }
        BUSY_STORE
    }
}
typedef decltype(busy_tile<2048, true, false>) busy_tile_t;
template [[host_name("busyA_glu")]] kernel busy_tile_t busy_tile<2048, true, false>;
template [[host_name("busyB_glu")]] kernel busy_tile_t busy_tile<2048, true, true>;
template [[host_name("busyA_down")]] kernel busy_tile_t busy_tile<512, false, false>;
template [[host_name("busyB_down")]] kernel busy_tile_t busy_tile<512, false, true>;
"""


def rest(source, name):
    """The generated layout that leaves busy experts to the other kernel."""
    body = cut(source, f"kernel void {name}(")
    return swap(body, (f"kernel void {name}(", f"kernel void {name}_rest("), ("threadgroup char * shmem [[threadgroup(0)]],", "device const uint * table [[buffer(9)]], threadgroup char * shmem [[threadgroup(0)]],"),
                ("const uint expert = d[0], offset = d[1], count = d[2];", "const uint expert = d[0], offset = d[1], count = d[2];\n    if (table[expert]) return;"))


def busy():
    c = {"current": (64, GLU, DOWN)}
    x = dict(q8=1, dec="i", drain=32, cols=128, block=16)
    c["today"] = (64, dict(x, joined=1), x)
    for kind in "AB":
        for cap in (16, 32, 48, 64):
            c[f"busy{kind}_{cap}"] = c["today"]
    return plan(c)


def ceiling():
    """What unpacking and loading cost today's INT8 tile at 4,096 tokens."""
    c = {"current": (64, GLU, DOWN)}
    b = dict(q8=1, dec="i", drain=32, cols=128, block=16)
    for name, skip in (("today", ""), ("noweights", "w"), ("noinputs", "a"), ("nothing", "wao"), ("nomul", "m")):
        x = dict(b, skip=skip) if skip else b
        c[name] = (64, dict(x, joined=1), x)
    return plan(c)


SETS = {"busy": busy, "ceiling": ceiling, "long": long, "packed2": packed2, "packed": packed, "int8": int8, "fetch": fetch, "both": lambda: join(decode, reduces), "reduces": reduces, "decode": decode, "drained": drained, "joined": joined, "stages": stages, "memory": memory}
