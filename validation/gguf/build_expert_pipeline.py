"""Reuse the output tile as two staging areas during paired expert projection."""
from .build_prefill_v2 import MATMUL
from .build_prefill import HOST
from .build_moe import build_variants,replace_once
from .build_short_q6 import HASHES

MODES=("control","dualtile","pairedtiles","skiprows","slotzero","swapgrid","foldgrid")

def alternate(f,unroll):
    # Two 64x32 half weight tiles plus two equally sized input tiles fit
    # exactly in the 64x64 FP32 output tile already allocated by the host.
    i=f.index("    threadgroup half * weights")
    j=f.index("    using WeightTile",i)
    pointers=f[i:j].replace("shmem","(shmem + bank*8192)")
    f=f[:i]+f[j:]
    i=f.index("    auto w = WeightTile")
    j=f.index("    mpp::tensor_ops",i)
    bindings=f[i:j]
    f=f[:i]+f[j:]
    i=f.index("    for (int k = 0;")
    j=f.index("        // Fetch",i)
    a=f.index("        mm.run(a0",j)
    load=f[j:a]
    barrier="threadgroup_barrier(mem_flags::mem_threadgroup);"
    if load.count(barrier)!=3:raise ValueError("Unexpected staging barriers")
    load=load.replace("            "+barrier+"\n","")
    setup=("    #pragma clang loop unroll_count(2)\n" if unroll else "")+f[i:j]+"        const int bank = (k/32)%2;\n"
    return f[:i]+setup+pointers+bindings+load+f[a:]

def apply(src,mode):
    if mode not in MODES:raise ValueError(mode)
    if mode=="control":return src
    s=src[MATMUL]
    a=s.index("kernel void kernel_mp_expert_pair(")
    b=s.index("\n}",a)
    f=s[a:b]
    if mode in ("dualtile","pairedtiles"):
        if "const size_t smem = wide ? 64*64*sizeof(float)" not in src[HOST]:raise ValueError("Unexpected tile allocation")
        f=alternate(f,mode=="pairedtiles")
    elif mode=="skiprows":
        f=replace_once(f,"const auto hi = (half2x4)(*(const device float2x4 *)(act[1] + k));","half2x4 hi;\n        if (count>32) hi = (half2x4)(*(const device float2x4 *)(act[1] + k));")
    elif mode=="slotzero":
        f=replace_once(f,"const int slot = (entry % args.ne20) % args.ne11;", "const int slot = args.ne11==1 ? 0 : (entry % args.ne20) % args.ne11;")
    elif mode in ("swapgrid","foldgrid"):
        old="ggml_metal_encoder_dispatch_threadgroups(enc, max_tiles, (ne01+31)/32, 1, 128, 1, 1);"
        if mode=="swapgrid":
            new="ggml_metal_encoder_dispatch_threadgroups(enc, (ne01+31)/32, max_tiles, 1, 128, 1, 1);"
            address="uint tile=tgpig.y;\n    uint column=tgpig.x;"
        else:
            new="ggml_metal_encoder_dispatch_threadgroups(enc, 4, max_tiles, (ne01+127)/128, 128, 1, 1);"
            address="""uint tile=tgpig.y;
    uint column=tgpig.z*4+tgpig.x;
    if (column*32>=uint(args.ne0)) return;"""
        src[HOST]=replace_once(src[HOST],old,new)
        f=f.replace("tgpig.x","tile").replace("tgpig.y","column")
        f=replace_once(f,"if (tile >= routes[0])",address+"\n    if (tile >= routes[0])")
    src[MATMUL]=s[:a]+f+s[b:]
    return src

def patch_sources(raw,mode):
    from .build_engine import shared_sources
    return apply(shared_sources(raw,"q5four"),mode)
if __name__=="__main__":build_variants(MODES,HASHES,patch_sources)
