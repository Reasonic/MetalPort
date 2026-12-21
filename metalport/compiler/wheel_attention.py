"""Direct Metal dispatch of masked attention templates supplied by PyTorch.

The headers remain part of the caller's installation. Only the verified
header pair and argument layout are accepted. No ATen SDPA call is made.
"""

import functools
import hashlib
import struct
from pathlib import Path
import torch
from ..runtime import record

_REVISION = "08187d9e0fba026dc8217405802ab5381dc88d90"


@functools.lru_cache(None)
def _load():
    k = Path(torch.__file__).parent / "include/ATen/native/mps/kernels"
    try:
        dec = (k / "DecodeAttention.h").read_bytes()
        pre = (k / "PrefillAttention.h").read_bytes()
    except OSError:
        return None
    if (hashlib.sha256(dec).hexdigest(), hashlib.sha256(pre).hexdigest()) != (
        "75d40b284985676ca7e4432a562c9203c8eb1cb83824fbcc5537c29b44856db9",
        "2aa9d742853715421cbbd977bc18aaa4f8a1e1995c7e919fe9c8fe7500abb637",
    ):
        return None
    src = """#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
#define IF_CONSTEXPR constexpr
namespace c10 {namespace metal {
template <typename T> using accum_t = float;
inline float max(float x,float y){return isnan(x)?x:(isnan(y)?y: ::metal::max(x,y));}
template<class T,class U> inline int ceil_div(T x,U y){return (x+y-1)/y;}
}}
"""
    src += (
        dec.decode().split("#define INSTANTIATE_SDPA_VECTOR(")[0]
        + '\nINSTANTIATE_SDPA_VECTOR_ONE(float,64,64,false,true,float,"_mp")\n#endif\n'
    )
    src += (
        pre.decode()
        .replace("#include <c10/metal/common.h>", "")
        .split("#define instantiate_attn_shapes_helper")[0]
        + "\ninstantiate_attn(mp,float,32,32,64,4,1,1,0,f,float)\n#endif\n"
    )
    return torch.mps.compile_shader(src)


def run(q, k, v, mask, scale):
    if torch.version.git_version != _REVISION or not (
        mask is not None
        and q.ndim == k.ndim == v.ndim == 4
        and q.shape[:2] == k.shape[:2]
        and k.shape == v.shape
        and q.size(3) == k.size(3) == 64
        and 0 < q.size(2) <= k.size(2) < 1024
        and q.numel()
        and k.numel() < 2**24
        and q.size(0) * q.size(1) * q.size(2) * k.size(2) <= 2**20
        and all(
            t.is_mps and t.dtype == torch.float32 and not t.is_neg()
            for t in (q, k, v, mask)
        )
        and type(scale) in (int, float)
        and 0 < scale <= 1
        and not torch.is_autocast_enabled("mps")
    ):
        return None
    lib = _load()
    if lib is None:
        return None
    q, k, v = [x.contiguous() for x in (q, k, v)]
    B, H, Q, D = q.shape
    N = k.shape[2]
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    mask = mask.expand(B, H, Q, N).contiguous()

    def pack(fmt, *args):
        return torch.tensor(
            list(struct.pack("<" + fmt, *args)), device=q.device, dtype=torch.uint8
        )

    def S(d):
        return tuple(x.stride(d) for x in (q, k, v))

    if Q <= 8:
        lib.sdpa_vector_float_64_64_mp(
            q,
            k,
            v,
            out,
            1,
            N,
            pack("4I", *S(1), 0),
            pack("4I", *S(2), 0),
            float(scale),
            mask,
            pack("4I", *mask.stride()[::-1]),
            pack("4I", *S(0), H),
            threads=(1024 * B * H, Q, 1),
            group_size=(1024, 1, 1),
        )
    else:
        lib.prefill_attention_mp_bq32_bk32_bd64_wm4_wn1_hm1_dc0_maskf(
            q,
            k,
            v,
            out,
            pack(
                "6i2f12q",
                B,
                H,
                D,
                Q,
                N,
                1,
                scale,
                1.0,
                *(s for x in (q, k, v, out) for s in x.stride()[:3]),
            ),
            pack("4q", *mask.stride()),
            mask,
            threads=(32 * ((Q + 31) // 32), H * 4, B),
            group_size=(32, 4, 1),
        )
    record("compiler/direct_metal_sdpa")
    return out
