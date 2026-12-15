"""Native Metal inference for the pinned MiniLM encoder and Qwen2.5 decoder."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent/".cache/wan-mlx"))
from metalport.language import mx, KV, grouped_attention
from metalport.mlx_ops import Linear


class TextMLX:
    def __init__(self,path,bits):
        if mx.default_device()!=mx.gpu:
            raise RuntimeError("MLX GPU required")
        self.cfg = json.loads((path/"config.json").read_text())
        weights = mx.load(str(path/"model.safetensors"))
        self.w = {}
        self.linear = {}
        for k,v in weights.items():
            if not k.endswith(".weight"):
                continue
            name = k.removesuffix(".weight")
            bias = weights.get(name+".bias")
            if v.ndim==2 and not name.startswith("embeddings.") and name!="model.embed_tokens":
                self.linear[name] = Linear(v.astype(mx.float16),None if bias is None else bias.astype(mx.float16),bits=bits)
            else:
                self.w[name] = v.astype(mx.float16)
                if bias is not None:
                    self.w[name+".bias"] = bias.astype(mx.float16)
        self.n = self.cfg["num_attention_heads"]
        self.d = self.cfg["hidden_size"]//self.n
        if self.cfg["model_type"]=="qwen2":
            if not self.cfg["tie_word_embeddings"]:
                raise ValueError("Only the pinned tied-embedding checkpoint is supported")
            self.head = Linear(self.w["model.embed_tokens"],bits=bits)
            self.stop = json.loads((path/"generation_config.json").read_text())["eos_token_id"]
        mx.eval(self.w)
        mx.clear_cache()

    def embed(self,data):
        ids = data["input_ids"]
        mask = data["attention_mask"].astype(mx.bool_)
        def norm(x,key):
            return mx.fast.layer_norm(x,self.w[key],self.w[key+".bias"],self.cfg["layer_norm_eps"])
        x = norm(self.w["embeddings.word_embeddings"][ids]+self.w["embeddings.token_type_embeddings"][0]
                 + self.w["embeddings.position_embeddings"][:ids.shape[1]],"embeddings.LayerNorm")
        for i in range(self.cfg["num_hidden_layers"]):
            key = f"encoder.layer.{i}."
            def proj(k):
                return self.linear[key+"attention.self."+k](x).reshape(*ids.shape,self.n,self.d).swapaxes(1,2)
            y = grouped_attention(proj("query"),proj("key"),proj("value"),mask=mask[:,None,None,:])
            x = norm(x+self.linear[key+"attention.output.dense"](y.swapaxes(1,2).reshape(x.shape)),key+"attention.output.LayerNorm")
            y = self.linear[key+"intermediate.dense"](x)
            x = norm(x+self.linear[key+"output.dense"](y*.5*(1+mx.erf(y*0.7071067811865476))),key+"output.LayerNorm")
        total = (x.astype(mx.float32)*mask[...,None]).sum(axis=1)
        return total/mx.maximum(mx.linalg.norm(total,axis=-1,keepdims=True),1e-12)

    def logits(self,ids,caches):
        x = self.w["model.embed_tokens"][ids]
        def norm(x,key):
            return mx.fast.rms_norm(x,self.w[key],self.cfg["rms_norm_eps"])
        for i,cache in enumerate(caches):
            key = f"model.layers.{i}."
            y = norm(x,key+"input_layernorm")
            def proj(k):
                z = self.linear[key+"self_attn."+k+"_proj"](y)
                z = z.reshape(*ids.shape,-1,self.d).swapaxes(1,2)
                return z if k=="v" else mx.fast.rope(z,self.d,traditional=False,base=self.cfg["rope_theta"],
                                                       scale=1.,offset=cache.length)
            q = proj("q")
            k,v = cache.append(proj("k"),proj("v"))
            z = grouped_attention(q,k,v,mask="causal" if ids.shape[1]>1 else None)
            x = x+self.linear[key+"self_attn.o_proj"](z.swapaxes(1,2).reshape(x.shape))
            y = norm(x,key+"post_attention_layernorm")
            gate = self.linear[key+"mlp.gate_proj"](y)
            x = x+self.linear[key+"mlp.down_proj"](gate*mx.sigmoid(gate)*self.linear[key+"mlp.up_proj"](y))
        return self.head(norm(x[:,-1],"model.norm")).astype(mx.float32)

    def generate(self,data):
        ids = data["input_ids"]
        if ids.shape[0]!=1 or ids.shape[1]+32>self.cfg["max_position_embeddings"]:
            raise ValueError("Use a single prompt within context")
        cache = [KV(ids.shape[1]+32) for _ in range(self.cfg["num_hidden_layers"])]
        result = []
        for i in range(32):
            logits = self.logits(ids if not i else ids[:,-1:],cache)
            prev = logits[0,ids[0]]
            logits[0,ids[0]] = mx.where(prev<0,prev*1.1,prev/1.1)
            token = mx.argmax(logits,axis=-1,keepdims=True)
            result.append(token)
            if token.item() in self.stop:
                break
            ids = mx.concatenate([ids,token],axis=1)
        return mx.concatenate(result,axis=1)


def candidate(name,path,data,bits,repeats):
    from time import perf_counter
    from statistics import median
    model = TextMLX(path,bits)
    inp = {k:mx.array(t.numpy().astype(np.int32)) for k,t in data.items()}
    fn = model.embed if name=="minilm" else model.generate
    mx.eval(inp)
    times = []
    for _ in range(repeats+1):
        start = perf_counter()
        value = fn(inp)
        mx.eval(value)
        times.append((perf_counter()-start)*1000)
    out = torch.from_numpy(np.array(value))
    if name=="qwen":
        out = out.long()
    row = {} if not repeats else dict(first_ms=times[0],warm_ms=times[1:],median_ms=median(times[1:]))
    return out,row
