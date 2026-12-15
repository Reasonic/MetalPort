"""Local Wan 2.1 1.3B text-to-video inference with staged weight loading."""
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import argparse
import gc
import html
import json
from contextlib import contextmanager
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / ".cache/wan"
sys.path.insert(0, str(ROOT/".cache/t2v-env"))

import numpy as np
import torch
from torch.nn import functional as F
from safetensors import safe_open
from diffusers import WanTransformer3DModel, AutoencoderKLWan, UniPCMultistepScheduler
from transformers import UMT5Config, UMT5EncoderModel, T5TokenizerFast

from metalport.diffusion import TemporalConv, load_block, rms_rotary, static_kv, video_attention, tile_axis
from metalport.runtime import session
from metalport.resident import ResidentCache
from text_video import write_video


def now():
    torch.mps.synchronize()
    return perf_counter()


def release():
    torch.mps.synchronize()
    gc.collect()
    torch.mps.empty_cache()


def encode(prompts):
    tokenizer = T5TokenizerFast.from_pretrained(DATA/"tokenizer", local_files_only=True)
    cleaned = [" ".join(html.unescape(html.unescape(s)).split()) for s in prompts]
    tokens = tokenizer(cleaned, return_tensors="pt", padding=True, max_length=512, truncation=True)
    config = UMT5Config.from_pretrained(DATA/"text_encoder", local_files_only=True)
    with torch.device("meta"):
        stack = UMT5EncoderModel(config).eval().encoder
    with safe_open(DATA/"text_encoder/model.safetensors", framework="pt", device="cpu") as src:
        return stream_stack(stack,src.get_tensor,tokens.input_ids,tokens.attention_mask,"mps")


def stream_stack(stack,read,ids,attention_mask,device):
    """Run UMT5 with an explicit row gather and one materialized block at a time."""
    # Read only the selected token rows of the 2 GB embedding table.
    x = F.embedding(ids, read("shared.weight")).to(device,torch.float32)
    mask = attention_mask.to(device)
    bias = (1-mask[:,None,None,:].float()) * torch.finfo(torch.float32).min
    pos = torch.arange(x.shape[1],device=device)
    for i, template in enumerate(stack.block):
        layer = load_block(template, read, f"encoder.block.{i}.", device,torch.float32)
        x = layer(x, attention_mask=bias, cache_position=pos)[0]
        if torch.device(device).type == "mps":
            torch.mps.synchronize()
        del layer
    norm = load_block(stack.final_layer_norm,read,"encoder.final_layer_norm.",device,torch.float32)
    x = norm(x) * mask[:,:,None]
    if not x.isfinite().all().item():
        raise RuntimeError("The text encoder produced nonfinite outputs")
    return F.pad(x, (0,0,0,512-x.shape[1]))


def transformer(dtype, backend="mps"):
    if backend not in ("mps","mlx","mlx8") or (backend != "mps" and dtype != torch.float16):
        raise ValueError("Expected MPS or an FP16 MLX transformer")
    net = WanTransformer3DModel.from_pretrained(
        DATA/"transformer", torch_dtype=dtype, local_files_only=True, use_safetensors=True).eval()
    if backend != "mps":
        from wan_mlx import WanMLX
        return WanMLX(net,8 if backend=="mlx8" else 16)
    return net.to("mps")


class Attention:
    """One processor per attention layer and per fixed pair of text prompts."""
    def __init__(self):
        self.kv = None

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
        if attention_mask is not None or attn.add_k_proj is not None:
            raise ValueError("Expected unmasked text-to-video attention")
        x = hidden_states
        if encoder_hidden_states is None:
            cos, sin = rotary_emb
            q = rms_rotary(attn.to_q(x),attn.norm_q.weight,cos,sin,attn.norm_q.eps)
            k = rms_rotary(attn.to_k(x),attn.norm_k.weight,cos,sin,attn.norm_k.eps)
            v = attn.to_v(x)
            k, v = (t.unflatten(2,(attn.heads,-1)) for t in (k,v))
        else:
            if self.kv is None:
                self.kv = static_kv(encoder_hidden_states, attn.to_k, attn.to_v, attn.heads, attn.norm_k)
            k,v = self.kv
            q = attn.norm_q(attn.to_q(x))
        y = video_attention(q.unflatten(2,(attn.heads,-1)), k, v).flatten(2)
        return attn.to_out[1](attn.to_out[0](y))


@contextmanager
def guided_predictor(net, context, fast):
    """Keep both CFG branches together and discard all cached projections on exit."""
    if hasattr(net,"predictor"):
        if not fast:
            raise ValueError("MLX requires batched guidance")
        with net.predictor(context) as predict:
            yield predict
        return
    originals = {}
    try:
        if fast:
            for block in net.blocks:
                for layer in (block.attn1,block.attn2):
                    originals[layer] = layer.processor
                    layer.set_processor(Attention())
        def predict(latents, t):
            x = latents.to(net.dtype)
            if fast:
                return net(x.expand(2,-1,-1,-1,-1).contiguous(),t.expand(2),context,return_dict=False)[0]
            return torch.cat([net(x,t.expand(1),c,return_dict=False)[0] for c in context.chunk(2)])
        yield predict
    finally:
        for layer, processor in originals.items():
            layer.set_processor(processor)


def noise(frames, height, width, seed):
    shape = (1,16,(frames-1)//4+1,height//8,width//8)
    return torch.randn(shape,generator=torch.Generator().manual_seed(seed)).to("mps")


def load_decoder(mode):
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d
    dtype = torch.float16 if mode in ("window16","balanced16") else torch.float32
    vae = AutoencoderKLWan.from_pretrained(
        DATA/"vae", torch_dtype=dtype, local_files_only=True, use_safetensors=True).eval()
    if mode in ("window32","window16","balanced16"):
        for name, layer in list(vae.decoder.named_modules()):
            if not isinstance(layer,WanCausalConv3d):
                continue
            t,h,w = layer.kernel_size
            if layer._padding != (w//2,w//2,h//2,h//2,t-1,0):
                raise ValueError("Unexpected causal padding")
            vae.decoder.set_submodule(name,TemporalConv(layer))
    # Each decoder invocation consumes one latent time slice. Bound queued
    # activations across tiles while retaining the decoder's temporal cache.
    def drain(module,inputs,output):
        torch.mps.synchronize()
        if torch.mps.driver_allocated_memory() > 6*1024**3:
            torch.mps.empty_cache()
    vae.decoder.register_forward_hook(drain)
    return vae.to("mps")


def decode_tensor(vae,z):
    mean, std = [z.new_tensor(v).view(1,-1,1,1,1)
                 for v in (vae.config.latents_mean,vae.config.latents_std)]
    y = vae.decode((z*std+mean).to(vae.dtype),return_dict=False)[0]
    return y[0].permute(1,2,3,0).float()


def tiled_decode(vae, z, balanced=False):
    """Independently decode contiguous latent tiles and feather in FP32 on CPU."""
    def starts(n):
        if n <= 32:
            return [0]
        count = (n-32+23)//24
        return [round(i*(n-32)/count) for i in range(count+1)]

    def weight(n, start, total):
        x = torch.ones(n)
        edge = min(64,n//2)
        ramp = torch.linspace(0.,1.,edge)
        if start:
            x[:edge] = ramp
        if start+n < total:
            x[-edge:] = ramp.flip(0)
        return x

    h,w = z.shape[-2:]
    image = torch.zeros(4*(z.shape[2]-1)+1,h*8,w*8,3)
    weights = torch.zeros(h*8,w*8)
    tile_h,ys = tile_axis(h,56,8) if balanced else (32,starts(h))
    tile_w,xs = tile_axis(w,56,8) if balanced else (32,starts(w))
    for y in ys:
        for x in xs:
            tile = z[...,y:y+tile_h,x:x+tile_w].clone(memory_format=torch.contiguous_format)
            decoded = decode_tensor(vae,tile).cpu()
            th,tw = decoded.shape[1:3]
            if not decoded.isfinite().all() or decoded.abs().amax((1,2,3)).min()<1e-5:
                raise RuntimeError(f"Invalid decoded tile at {x}, {y}")
            mask = weight(th,y*8,h*8)[:,None] * weight(tw,x*8,w*8)[None,:]
            a,b = slice(y*8,y*8+th),slice(x*8,x*8+tw)
            image[:,a,b] += decoded*mask[:,:,None]
            weights[a,b] += mask
        print(f"Decoded latent row {y} of {h}",flush=True)
    if (weights<=0).any():
        raise RuntimeError("Gap between decoder tiles")
    return image / weights[None,:,:,None]


def decode(z,mode="native",vae=None):
    tiled = max(z.shape[-2:])>32
    if vae is None:
        vae = load_decoder(mode)
    y = tiled_decode(vae,z,balanced=mode=="balanced16") if tiled else decode_tensor(vae,z)
    if not y.isfinite().all().item():
        raise RuntimeError("Nonfinite VAE output")
    # Catch a flat-color prefix even when the later frames have motion.
    if (y.std(dim=(1,2)).mean(dim=1) < 1.e-5).any().item():
        raise RuntimeError("Unexpected solid frame in VAE output")
    return np.rint(np.clip((y.cpu().numpy()+1)*127.5,0,255)).astype(np.uint8)


def denoise(model, context, latents, steps, guidance, fast):
    # UniPC solves tiny linear systems. Keep that scheduling math in FP32 on
    # CPU, with the 30-layer transformer and both guidance branches on MPS.
    scheduler = UniPCMultistepScheduler.from_pretrained(DATA/"scheduler",local_files_only=True)
    scheduler.set_timesteps(steps,device="cpu")
    with guided_predictor(model, context.to(model.dtype), fast) as predict:
        times = []
        for i,t in enumerate(scheduler.timesteps):
            start = now()
            pos, neg = predict(latents,t.to("mps")).float().chunk(2)
            pred = neg + guidance*(pos-neg)
            z = scheduler.step(pred.cpu(), t, latents.cpu(), return_dict=False)[0]
            if not torch.isfinite(z).all():
                raise RuntimeError(f"Nonfinite latents at step {i+1}. Try --bf16")
            latents = z.to("mps")
            times.append(now()-start)
            if i==0 or (i+1)%5==0 or i==steps-1:
                print(f"Step {i+1}/{steps} in {times[-1]:.2f} s",flush=True)
        return latents, times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt",nargs="?")
    parser.add_argument("--resume",action="store_true",help="Only decode the adjacent saved .npy and .json pair")
    parser.add_argument("output", type=Path)
    parser.add_argument("--negative", default="blurry, still image, overexposed, low quality, distorted, watermark, text, subtitles")
    parser.add_argument("--steps",type=int,default=25)
    parser.add_argument("--frames",type=int,default=17)
    parser.add_argument("--fps",type=int,default=8)
    parser.add_argument("--height",type=int,default=256)
    parser.add_argument("--width",type=int,default=256)
    parser.add_argument("--seed",type=int,default=41)
    parser.add_argument("--guidance",type=float,default=5.)
    parser.add_argument("--bf16",action="store_true")
    parser.add_argument("--decoder",choices=["native","window32","window16","balanced16"], default="window32")
    parser.add_argument("--save-latents",action="store_true")
    parser.add_argument("--baseline",action="store_true",help="Use sequential Diffusers attention")
    parser.add_argument("--backend", choices=["mps","mlx","mlx8"], default="mps",
                        help="Denoiser blocks only. mlx8 uses experimental 8-bit weights")
    parser.add_argument("--repeat", type=int, default=1,
                        help="Repeat in-process with resident model and prompt, writing numbered clips")
    args = parser.parse_args()
    if args.repeat < 1 or (args.resume and args.repeat != 1):
        parser.error("Use a positive repeat count, or a single decode with --resume")
    prior = None
    if args.resume:
        args.save_latents = True
        if args.prompt is not None:
            parser.error("Omit prompt when resuming a saved video")
        prior = json.loads(args.output.with_suffix(".json").read_text())
        if prior["model"]!="Wan-AI/Wan2.1-T2V-1.3B-Diffusers":
            parser.error("Incompatible saved video")
        for k in ("height","width","frames","seed","steps","guidance","prompt","negative","bf16","baseline","fps"):
            setattr(args,k,prior["settings"][k])
        args.backend = prior["settings"].get("backend","mps")
    if args.backend != "mps" and (args.baseline or args.bf16):
        parser.error("MLX uses FP16 activations and batched guidance")
    if args.backend == "mlx8" and not args.resume:
        print("Experimental 8-bit weights exceeded the FP16 error limit. Use --backend mlx for speed.")
    if args.bf16 and not args.baseline:
        print("Using the original BF16 processors because the optimized variant missed the accuracy gate.")
        args.baseline = True
    if not args.prompt:
        parser.error("Supply a text prompt or --resume")
    if (args.frames-1)//4+1 > 1024 or max(args.width,args.height)//16>1024:
        parser.error("Video exceeds this checkpoint's rotary position tables")
    if args.frames<5 or args.frames%4!=1 or min(args.width,args.height)<64 or args.width%16 or args.height%16:
        parser.error("Use 4n+1 frames and dimensions divisible by 16, at least 64")
    if (not 2<=args.steps<=1000 or args.fps<1 or not np.isfinite(args.guidance)
            or not args.prompt.strip() or args.output.suffix!=".mp4"):
        parser.error("Check prompt, guidance, steps, fps and .mp4 output")
    torch.set_num_threads(4)
    with ResidentCache("prompt","transformer","decoder") as cache:
        for i in range(args.repeat):
            output = args.output if not i else args.output.with_stem(f"{args.output.stem}-repeat{i+1}")
            generate(argparse.Namespace(**{**vars(args),"output":output}),
                     cache if args.repeat>1 else None, prior)


def generate(args, cache=None, prior=None):
    """Generate one validated request. Use one cache per serial, fixed-checkpoint session."""
    report = dict(model="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",torch=torch.__version__,
                  settings={**vars(args),"output":str(args.output)},fallback=False, stages={},device="mps", decoder_tiled=max(args.width,args.height)>256)
    if args.backend != "mps" and not args.resume:
        try:
            from wan_mlx import mx
        except ModuleNotFoundError as exc:
            if exc.name != "mlx":
                raise
            raise SystemExit("Install mlx==0.32.5 to use the optional MLX backend") from exc
        report["mlx"] = mx.__version__
        mx.reset_peak_memory()
    report["cache_hits"] = []
    def obtain(slot,key,load):
        if cache is None:
            return load()
        value,hit = cache.get(slot,key,load)
        if hit:
            report["cache_hits"].append(slot)
        return value
    with session("mps") as calls:
        start = now()
        def run(name,fn):
            begin = now()
            with Memory() as mem:
                result = fn()
                elapsed = now()-begin
            report["stages"][name] = dict(seconds=elapsed, **mem.peak)
            print(name,report["stages"][name],flush=True)
            return result
        if args.resume:
            for field in ("mlx","block_bytes","mlx_peak_bytes"):
                if field in prior:
                    report[field] = prior[field]
            report["stages"] = {k:prior["stages"][k] for k in ("text","load_transformer","denoise")}
            report["step_seconds"] = prior["step_seconds"]
            data = np.load(args.output.with_suffix(".npy"),allow_pickle=False)
            if (data.dtype != np.float32 or not np.isfinite(data).all()
                    or data.shape != (1,16,(args.frames-1)//4+1,args.height//8,args.width//8)):
                raise ValueError("Incompatible saved latents")
            z = torch.from_numpy(data).to("mps")
        else:
            prompts = (args.prompt,args.negative)
            context = run("text",lambda:obtain("prompt",prompts,lambda:encode(list(prompts))))
            release()
            dtype = torch.bfloat16 if args.bf16 else torch.float16
            model = run("load_transformer",lambda:obtain("transformer",(dtype,args.backend),
                                                          lambda:transformer(dtype,args.backend)))
            z = noise(args.frames,args.height,args.width,args.seed)
            z, report["step_seconds"] = run("denoise",lambda:denoise(
                model,context,z,args.steps,args.guidance,not args.baseline))
            if args.backend != "mps":
                report["mlx_peak_bytes"] = mx.get_peak_memory()
                report["block_bytes"] = model.stack.nbytes
            del model,context
            release()
            if args.save_latents:
                args.output.parent.mkdir(parents=True,exist_ok=True)
                np.save(args.output.with_suffix(".npy"),z.cpu().numpy())
                args.output.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n")
        frames = run("load_and_decode",lambda:decode(z,args.decoder,
                     obtain("decoder",args.decoder,lambda:load_decoder(args.decoder))))
        if frames.shape != (args.frames,args.height,args.width,3):
            raise ValueError(f"Unexpected video shape {frames.shape}")
        change = float(abs(np.diff(frames.astype(np.float32),axis=0)).mean())
        if not change or frames.std()<1:
            raise ValueError("No motion or contrast")
        run("export_and_verify",lambda:write_video(args.output,frames,args.fps))
        elapsed = now()-start
        if args.resume:
            report["resume_seconds"] = elapsed
            report["successful_stage_seconds"] = sum(s["seconds"] for s in report["stages"].values())
        else:
            report["total_seconds"] = elapsed
        report.update(mean_frame_delta_255=change,calls=dict(calls))
        print(f"{args.output} in {elapsed:.2f} s",flush=True)
        args.output.with_suffix(".json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


class Memory:
    """Sample MPS allocations. Driver memory includes allocator caches."""
    def sample(self):
        for label,value in (("tensor_bytes",torch.mps.current_allocated_memory()),
                            ("driver_bytes",torch.mps.driver_allocated_memory())):
            self.peak[label] = max(self.peak.get(label,0), value)

    def __enter__(self):
        import threading
        self.peak = {}
        self.stop = threading.Event()
        def record():
            while not self.stop.wait(.05):
                self.sample()
        self.thread = threading.Thread(target=record, daemon=True)
        self.sample()
        self.thread.start()
        return self

    def __exit__(self,*exc):
        self.stop.set()
        self.thread.join()
        self.sample()


if __name__ == "__main__":
    main()
