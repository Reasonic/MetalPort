"""Run the three-step dense FastWan port or evaluate step reuse on original Wan."""
import argparse
import json
from pathlib import Path
from wan_video import (ROOT, WanTransformer3DModel, torch, transformer, now, session, decode,
                       write_video, release, encode, denoise, noise)
from wan_mlx import WanMLX, mx
from metalport.steps import StepCache
from verify_wan import check
from compare_wan_mlx import rgb_error


FASTWAN_ROWS = 8192
FASTWAN_HEAD_CHUNK = 1


def select_fusion(requested, rows, head_chunk, kv_stride):
    """Choose the measured dense layout and preserve an explicit opt-out."""
    if requested is False:
        return False
    from metalport.mlx_rotary import available
    eligible = (rows == FASTWAN_ROWS and head_chunk == FASTWAN_HEAD_CHUNK
                and kv_stride == 1 and available(trial=requested is True))
    if requested and not eligible:
        raise ValueError("Fused rotary requires an eligible GPU, software, exact probe and default dense layout")
    return eligible


def fastwan(*, rows=FASTWAN_ROWS, head_chunk=FASTWAN_HEAD_CHUNK, kv_stride=1, fused_rotary=None):
    enabled = select_fusion(fused_rotary, rows, head_chunk, kv_stride)
    path = ROOT/".cache/ports/fastwan"
    net,info = WanTransformer3DModel.from_pretrained(
        path,torch_dtype=torch.float16,local_files_only=True,use_safetensors=True,output_loading_info=True)
    dropped = {f"blocks.{i}.to_gate_compress.{k}" for i in range(30) for k in ("weight","bias")}
    if (set(info["unexpected_keys"]) != dropped or info["missing_keys"] or info["mismatched_keys"]):
        raise ValueError("Unexpected FastWan parameters")
    model = WanMLX(net.eval(),16)
    model.stack.chunk_rows = rows
    model.stack.head_chunk = head_chunk
    model.stack.kv_stride = kv_stride
    for layer in model.stack.layers:
        layer.fused_rotary = enabled
    return model


def sample(net,context,z,gen):
    times = []
    with net.predictor(context.half()) as predict:
        for t,nxt in ((1000,757),(757,522),(522,0)):
            start = now()
            velocity = predict(z,torch.tensor(t,device="mps")).float()
            z = z-velocity*(t/1000)
            if nxt:
                eps = torch.randn(z.shape,generator=gen).to(z.device)
                z = z*(1-nxt/1000)+eps*(nxt/1000)
            if not torch.isfinite(z).all():
                raise ValueError("Nonfinite FastWan latent")
            times.append(now()-start)
            print(t,times[-1],flush=True)
    return z,times


def run(args):
    original = args.source
    distilled = args.threshold is None
    stem = args.output
    if not stem or stem == original or Path(stem).name != stem or Path(original).name != original:
        raise ValueError("Choose a new basename")
    dest = Path("outputs",stem+".mp4")
    if args.prompt is not None:
        if not distilled or not args.prompt.strip():
            raise ValueError("Use custom prompts with the distilled model only")
        if (args.frames<5 or args.frames%4!=1 or args.frames>4093 or
                any(v<64 or v%16 or v>16384 for v in (args.width,args.height)) or args.fps<1):
            raise ValueError("Use 4n+1 frames and multiples of 16 for both dimensions")
        cfg = dict(prompt=args.prompt,frames=args.frames,width=args.width,height=args.height,
                   seed=args.seed,fps=args.fps,bf16=False,baseline=False)
        original = None
    else:
        cfg = json.loads(Path("outputs",original+".json").read_text())["settings"]
    if distilled:
        cfg.update(steps=3,guidance=1,negative="")
        # Source fixtures may have been generated with different attention settings.
        cfg.pop("kv_stride",None)
        cfg.pop("head_chunk",None)
        if not args.standard_attention:
            cfg["head_chunk"]=FASTWAN_HEAD_CHUNK
    cfg.update(resume=False,output=str(dest),decoder=args.decoder,backend="mlx",repeat=1,save_latents=False)
    report = dict(model="FastVideo/FastWan2.1-T2V-1.3B-Diffusers" if distilled else "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                  settings=cfg,reference=original,threshold=args.threshold,attention="dense",stages={})
    def stage(name,fn):
        start = now()
        result = fn()
        report["stages"][name] = now()-start
        print(name,report["stages"][name],flush=True)
        return result
    start = now()
    prompts = [cfg["prompt"]] if distilled else [cfg["prompt"],cfg["negative"]]
    context = stage("text",lambda:encode(prompts))
    release()
    if distilled:
        rows = None if args.standard_attention else FASTWAN_ROWS
        report["query_rows"]=rows
        net = stage("load",lambda: fastwan(rows=rows,head_chunk=cfg.get("head_chunk"),
                                           fused_rotary=args.fused_rotary))
        report["fused_rotary"] = net.stack.layers[0].fused_rotary
    else:
        net = stage("load",lambda: transformer(torch.float16,"mlx"))
    z = noise(cfg["frames"],cfg["height"],cfg["width"],cfg["seed"])
    if distilled:
        gen = torch.Generator().manual_seed(cfg["seed"])
        torch.randn(z.shape,generator=gen)  # advance past the initial latent
        z,times = stage("denoise",lambda:sample(net,context,z,gen))
        report["timesteps"] = [1000,757,522]
    else:
        cache = StepCache(args.threshold,cfg["steps"])
        net.stack.cache = cache
        z,times = stage("denoise",lambda:denoise(net,context,z,cfg["steps"],cfg["guidance"],True))
        report["reused_indices"] = cache.reused
    report["step_seconds"] = times
    del net,context
    release()
    mx.clear_cache()
    frames = stage("decode",lambda:decode(z,args.decoder))
    stage("export",lambda:write_video(dest,frames,cfg["fps"]))
    report["total_seconds"] = now()-start
    dest.with_suffix(".json").write_text(json.dumps(report,indent=2,allow_nan=False))
    report["encoded"] = check(stem)
    if original is not None:
        report.update(rgb_error(original,stem))
    dest.with_suffix(".json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(stem,report["total_seconds"],report.get("rgb_psnr_db"),report.get("reused_indices"))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",nargs="?",default="wan-lighthouse-mlx16",
                        help="Benchmark against an existing Wan clip basename without extension")
    parser.add_argument("output")
    parser.add_argument("--decoder",choices=["window16","balanced16"],default="window16")
    parser.add_argument("--prompt",help="Generate from new text instead of a saved fixture")
    parser.add_argument("--fused-rotary", action=argparse.BooleanOptionalAction, default=None,
                        help="Use fused RMS normalization and rotary encoding for supported FastWan runs")
    parser.add_argument("--standard-attention",action="store_true",help="Use the original unchunked FastWan attention for comparison")
    for key,default in dict(frames=17,width=512,height=320,seed=42,fps=16).items():
        parser.add_argument("--"+key,type=int,default=default)
    parser.add_argument("--threshold",type=float,help="Use residual reuse on the original model instead of distillation")
    torch.set_num_threads(4)
    with session("mps"):
        run(parser.parse_args())
