"""Extract one standard dense decoder layer from a trusted local GGUF. CPU only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import gguf


def extract(path, dest, count, seed):
    r = gguf.GGUFReader(str(path))
    tensors = {t.name: t for t in r.tensors}
    field = lambda k: r.fields[k].contents()
    arch = field("general.architecture")
    if arch not in ("llama", "qwen2"):
        raise ValueError("Expected a dense llama or qwen2 architecture")
    get = lambda k: field(arch + "." + k)
    d = get("embedding_length")
    heads, kv = get("attention.head_count"), get("attention.head_count_kv")
    hidden = get("feed_forward_length")
    hd = d // heads
    eps = get("attention.layer_norm_rms_epsilon")
    base = r.fields.get(arch + ".rope.freq_base")
    base = base.contents() if base else 10000.0
    if (hd not in (64,128) or heads*hd != d or heads % kv or not 4 <= count <= 4096
            or get("context_length") < count or hidden > 32768 or d > 8192
            or any("rope.scaling" in k or "sliding_window" in k for k in r.fields)):
        raise ValueError("Unsupported dimensions, position scaling or windowing")
    for key, expected in (("attention.key_length",hd), ("attention.value_length",hd),
                          ("rope.dimension_count",hd)):
        if arch+"."+key in r.fields and get(key) != expected:
            raise ValueError("Nonstandard head dimensions")
    sizes = {"attn_norm.weight":[d], "attn_q.weight":[d,d], "attn_k.weight":[d,kv*hd],
             "attn_v.weight":[d,kv*hd], "attn_output.weight":[d,d], "ffn_norm.weight":[d],
             "ffn_gate.weight":[d,hidden], "ffn_up.weight":[d,hidden], "ffn_down.weight":[hidden,d]}
    bias = arch == "qwen2"
    if bias:
        for name in ('attn_q','attn_k','attn_v'):
            sizes[name+'.bias'] = sizes[name+'.weight'][1:]
    names = {k[6:] for k in tensors if k.startswith("blk.0.")}
    if names != set(sizes):
        raise ValueError(f"Unexpected or missing layer weights {names ^ set(sizes)}")
    dest.mkdir(parents=True,exist_ok=True)
    meta = dict(architecture=arch, name=field("general.name"), d=d, heads=heads, kv=kv,
                hidden=hidden, eps=eps, base=base, bias=bias, seed=seed, count=count, weights={})
    rows = []
    data = {}
    for name, shape in sizes.items():
        t = tensors["blk.0."+name]
        if list(t.shape) != shape or t.tensor_type.name not in (("F32",) if len(shape)==1 else ("Q5_K","Q6_K","Q8_0")):
            raise ValueError("Unsupported weight " + name)
        raw=t.data.tobytes()
        (dest/name).write_bytes(raw)
        rows.append(str(t.tensor_type.value))
        meta["weights"][name] = dict(shape=shape,type=t.tensor_type.name,sha256=hashlib.sha256(raw).hexdigest())
        data[name]=t
    # Rotate independent real embedding rows. No prompt or model download.
    emb=tensors["token_embd.weight"]
    ids=np.random.default_rng(seed).integers(32,min(emb.shape[1],32000), size=(2,count))
    x=gguf.quants.dequantize(emb.data[ids.reshape(-1)],emb.tensor_type).astype('<f4').reshape(2,count,d)
    if not np.isfinite(x).all() or np.array_equal(x[0],x[1]):
        raise ValueError("Invalid embeddings")
    x.tofile(dest/"input")
    meta["embedding_sha256"]=hashlib.sha256(x.tobytes()).hexdigest()
    (dest/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    (dest/"config").write_text(" ".join(map(str,[d,heads,kv,hidden,eps,base,int(bias),count,*rows]))+"\n")
    print(meta['name'],d,heads,kv,hidden,flush=True)
    # Independent 4-position FP64 reference, including FP16 storage of K/V.
    def w(name):
        t=data[name]
        return gguf.quants.dequantize(t.data,t.tensor_type).astype(np.float64)
    def linear(a,name):
        b=np.einsum("btk,mk->btm",a,w(name+".weight"),optimize=False)
        if not np.isfinite(b).all():
            raise ValueError("Invalid FP64 projection")
        return b+w(name+".bias") if name+".bias" in data else b
    def rms(a,name):
        return a/np.sqrt(np.mean(a*a,axis=-1,keepdims=True)+eps)*w(name+".weight")
    a=x[:,:4].astype(np.float64)
    z=rms(a,"attn_norm")
    q,k,v=[linear(z,"attn_"+c).reshape(2,4,-1,hd) for c in "qkv"]
    def rope(t):
        # GGUF llama uses adjacent pairs, qwen2 uses half-split Neox.
        if arch=="qwen2":
            u,b=np.split(t,2,axis=-1)
        else:
            u,b=t[...,::2],t[...,1::2]
        angle=np.arange(4)[:,None,None]*base**(-np.arange(0,hd,2)/hd)
        c,s=np.cos(angle),np.sin(angle)
        if arch=="qwen2":
            return np.concatenate((u*c-b*s,b*c+u*s),axis=-1)
        return np.stack((u*c-b*s,b*c+u*s),axis=-1).reshape(2,4,-1,hd)
    q,k=rope(q),rope(k)
    k,v=[np.repeat(t.astype(np.float16).astype(np.float64),heads//kv,axis=2) for t in (k,v)]
    scores=np.einsum("bthd,bshd->bhts",q,k)/np.sqrt(hd)
    scores[:,:,np.triu_indices(4,1)[0],np.triu_indices(4,1)[1]]=-np.inf
    e=np.exp(scores-scores.max(-1,keepdims=True))
    ctx=np.einsum("bhts,bshd->bthd",e/e.sum(-1,keepdims=True),v).reshape(2,4,d)
    h=a+linear(ctx,"attn_output")
    f=rms(h,"ffn_norm")
    g=linear(f,"ffn_gate")
    out=h+linear((g/(1+np.exp(-g)))*linear(f,"ffn_up"),"ffn_down")
    if not np.isfinite(out).all():
        raise ValueError("Invalid independent reference")
    out.astype("<f4").tofile(dest/"reference")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("gguf",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--count",type=int,default=2048)
    p.add_argument("--seed",type=int,default=13257)
    args=p.parse_args()
    extract(args.gguf,args.dest,args.count,args.seed)
