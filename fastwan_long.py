"""Single-shot FastWan timing with global attention, progress and resumable steps."""
import time
started = time.perf_counter()
import argparse
import json
import resource
from pathlib import Path

import numpy as np
from wan_trials import (FASTWAN_HEAD_CHUNK, FASTWAN_ROWS, fastwan, mx, torch, select_fusion,
                        session, now, release, encode, write_video, check)
from wan_video import Memory, decode


def save(path,report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def resolve_head_chunk(args, previous=None):
    if args.standard_attention or args.kv_stride != 1:
        return None
    if args.head_chunk is not None:
        return args.head_chunk
    if previous is not None:
        # Older checkpoints lack this key and used the original dense layout.
        return previous["settings"].get("head_chunk")
    return FASTWAN_HEAD_CHUNK


def resolve_fusion(args, previous=None):
    requested = args.fused_rotary
    if previous is not None:
        original = previous.get("fused_rotary", False)
        if requested is not None and requested != original:
            raise ValueError("Resume requires the original rotary implementation")
        requested = original
    return select_fusion(requested, args.rows, resolve_head_chunk(args, previous), args.kv_stride)


def resolve_joined(args, previous=None):
    requested = args.join_queries
    if previous is not None:
        original = previous.get("join_queries", False)
        if requested is not None and requested != original:
            raise ValueError("Resume requires the original query layout")
        requested = original
    if requested:
        tokens = (1+(args.frames+2)//4)*(args.width//16)*(args.height//16)
        if resolve_head_chunk(args, previous) is None or args.kv_stride != 1 or tokens*1536 > 2**26:
            raise ValueError("Joined queries require dense head batching and at most 43,690 tokens")
    return bool(requested)


def run(args):
    cfg = dict(width=args.width,height=args.height,fps=args.fps,frames=args.frames,
               seed=args.seed,steps=3,decoder="balanced16",prompt=args.prompt)
    if args.tiny:
        from wan_tiny import TinyDecoder, WEIGHTS, verify_weights
        if not WEIGHTS.is_file():
            raise FileNotFoundError(f"Download taew2_1.pth to {WEIGHTS} before running")
        verify_weights()
        cfg["decoder"]="taew2_1"
    if args.kv_stride != 1:
        cfg["kv_stride"]=args.kv_stride
    frames = ((cfg["frames"]-1+3)//4)*4+1
    shape = (1,16,1+(frames-1)//4,cfg["height"]//8,cfg["width"]//8)
    path = Path("outputs",args.name+".mp4")
    meta = path.with_suffix(".json")
    prev=json.loads(meta.read_text()) if args.resume else None
    head_chunk=resolve_head_chunk(args,prev)
    if head_chunk is not None:
        cfg["head_chunk"]=head_chunk
    use_fusion = resolve_fusion(args, prev)
    joined = resolve_joined(args, prev)
    checkpoint_dir = Path(".cache/ports")/args.name
    checkpoint_dir.mkdir(exist_ok=True,parents=True)
    steps = ((1000,757),(757,522),(522,0))
    report = dict(model="FastVideo/FastWan2.1-T2V-1.3B-Diffusers",settings=cfg,
                  generated_frames=frames,attention="global dense",query_rows=args.rows,
                  tokens=shape[2]*shape[3]*shape[4]//4,torch=torch.__version__,mlx=mx.__version__,
                  stages={},blocks={},resumes=0)
    report["fused_rotary"] = use_fusion
    report["join_queries"] = joined
    if args.kv_stride != 1:
        report["attention"]="stratified global KV, rotating by layer"
        report["keys_per_layer"]=(report["tokens"]+args.kv_stride-1)//args.kv_stride
    if args.resume:
        if prev["settings"]!=cfg or prev["query_rows"]!=args.rows or prev["model"]!=report["model"]:
            raise ValueError("Saved settings differ")
        report=prev
        report["resumes"]+=1
    elif meta.exists() or path.exists():
        raise ValueError("Use --resume or a fresh output name")
    def stage(name,fn):
        mx.reset_peak_memory()
        start=now()
        with Memory() as mem:
            out=fn()
            mx.synchronize()
            elapsed=now()-start
        row=dict(seconds=elapsed,**mem.peak,mlx_peak_bytes=mx.get_peak_memory(),
                 process_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        report["stages"][name]=row
        print(name,row,flush=True)
        save(meta,report)
        return out
    def progress(index):
        if index==1 or index%5==0:
            elapsed=now()-step_start
            report["blocks"][f"{t}/{index}"]=elapsed
            print(f"t={t} block {index}/30 at {elapsed:.2f}s, MLX peak {mx.get_peak_memory()/1e9:.2f} GB",flush=True)
            save(meta,report)
    mx.set_cache_limit(768<<20)
    start=now()
    save(meta,report)
    gen=torch.Generator().manual_seed(cfg["seed"])
    z=torch.randn(shape,generator=gen)
    done=0
    for t,nxt in steps:
        file=checkpoint_dir/f"{t}.npy"
        if not (args.resume and file.is_file() and str(t) in report["stages"]):
            break
        if nxt:
            torch.randn(shape,generator=gen)
        z=torch.from_numpy(np.load(file,allow_pickle=False))
        if z.shape!=shape or not torch.isfinite(z).all():
            raise ValueError("Invalid saved latent")
        done+=1
    if done<len(steps):
        if args.cache_prompt:
            from wan_context import encode_cached
            ctx,hit=stage("text",lambda:encode_cached(cfg["prompt"]))
            report["prompt_cache_hit"]=hit
        else:
            ctx=stage("text",lambda:encode([cfg["prompt"]]))
        release()
        net=stage("load",lambda: fastwan(rows=args.rows,head_chunk=head_chunk,
                                       kv_stride=args.kv_stride,fused_rotary=use_fusion))
        for layer in net.stack.layers:
            layer.join_queries = joined
        net.stack.progress=progress
        z=z.to("mps")
        with net.predictor(ctx.half()) as predict:
            for t,nxt in steps[done:]:
                def step():
                    velocity=predict(z,torch.tensor(t,device="mps")).float()
                    clean=z-velocity*(t/1000)
                    if nxt:
                        clean=clean*(1-nxt/1000)+torch.randn(shape,generator=gen).to("mps")*(nxt/1000)
                    if not torch.isfinite(clean).all():
                        raise ValueError("Invalid latent")
                    return clean
                step_start=now()
                z=stage(str(t),step)
                report.setdefault("fused_calls", {})[str(t)] = sum(b.fused_calls for b in net.stack.layers)
                for b in net.stack.layers:
                    b.fused_calls = 0
                save(meta,report)
                temp=checkpoint_dir/"saving.npy"
                np.save(temp,z.cpu().numpy())
                temp.replace(checkpoint_dir/f"{t}.npy")
        del predict,net,ctx
        release()
        mx.clear_cache()
    if args.tiny:
        images=stage("decode",lambda:TinyDecoder().decode(z))
    else:
        images=stage("decode",lambda:decode(z.to("mps"),cfg["decoder"]))
    if images.shape!=(frames,cfg["height"],cfg["width"],3):
        raise ValueError("Decoder shape mismatch")
    stage("export",lambda:write_video(path,images[:cfg["frames"]],cfg["fps"]))
    report["invocation_seconds"]=now()-start
    report["invocation_with_imports_seconds"]=time.perf_counter()-started
    report["denoise_seconds"]=sum(report["stages"][str(t)]["seconds"] for t,_ in steps)
    report["total_seconds"]=report["invocation_seconds"] if not report["resumes"] else sum(row["seconds"] for row in report["stages"].values())
    save(meta,report)
    del images
    report["encoded"]=check(args.name)
    save(meta,report)
    print("COMPLETE",report["total_seconds"],report["encoded"],flush=True)


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",default="fastwan-sailboat-720p-10s")
    p.add_argument("--prompt",default='A small sailboat with a vivid orange sail glides across a blue alpine lake, wind fills the sail, a narrow trail of ripples follows the boat, misty mountains in the distance, realistic wide shot, natural light, steady camera')
    p.add_argument("--seed",type=int,default=108)
    p.add_argument("--width",type=int,default=1280)
    p.add_argument("--height",type=int,default=720)
    p.add_argument("--frames",type=int,default=160,help="Number delivered after trimming to length")
    p.add_argument("--fps",type=int,default=16)
    p.add_argument("--rows",type=int,default=FASTWAN_ROWS)
    p.add_argument("--cache-prompt",action="store_true",
                   help="Reuse this prompt’s local FP16 text encoding across seeds")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--tiny",action="store_true",help="Use the approximate Wan 2.1 TAEHV decoder")
    p.add_argument("--kv-stride",type=int,default=1,help="Keep one global key/value per group (1 is dense)")
    p.add_argument("--join-queries",action=argparse.BooleanOptionalAction, default=None,
                   help="Share projections and group all query tiles for moderate dense grids")
    p.add_argument("--fused-rotary", action=argparse.BooleanOptionalAction, default=None,
                   help="Combine FP16 RMS normalization and rotary encoding on a validated GPU")
    layout=p.add_mutually_exclusive_group()
    layout.add_argument("--head-chunk",type=int,help="Heads per full-attention call (default 1 for new dense runs)")
    layout.add_argument("--standard-attention",action="store_true",help="Use the original full-attention layout for comparison")
    args=p.parse_args(argv)
    if args.standard_attention and args.kv_stride!=1:
        p.error("--standard-attention requires --kv-stride 1")
    if args.head_chunk is not None and (not 1<=args.head_chunk<=12 or args.kv_stride!=1):
        p.error("--head-chunk requires full attention and 1 to 12 heads per call")
    if (not args.prompt.strip() or args.fps<1 or not 5<=args.frames<=4093 or
            any(v<64 or v%16 or v>16384 for v in (args.width,args.height))):
        p.error("Expected a prompt, positive fps, 5-4093 frames and dimensions divisible by 16")
    tokens=(1+(args.frames+2)//4)*(args.width//16)*(args.height//16)
    if not 1<=args.kv_stride<=tokens:
        p.error("Invalid key/value stride")
    if args.name in ("",".","..") or Path(args.name).name!=args.name or args.rows<1:
        p.error("Expected a basename and positive query chunk length")
    return args


if __name__=="__main__":
    args=parse_args()
    torch.set_num_threads(4)
    with session("mps"):
        run(args)
