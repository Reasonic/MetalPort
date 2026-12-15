"""Match every denoising checkpoint and every decoded frame to a dense reference."""
from pathlib import Path
import json
import hashlib
import argparse
import numpy as np
from compare_wan_mlx import load, rgb_error


def verify(original, trial, replay=None):
    a,b=load(original),load(trial)
    video=replay or original
    ref=load(video)
    if replay and (not ref.get("decoder_only") or ref.get("source")!=original):
        raise ValueError("Unexpected decoder replay")
    for name,entry in ((original,a),(trial,b)):
        if (entry["attention"]!="global dense" or entry["settings"].get("kv_stride",1)!=1
                or entry["resumes"] or entry["model"]!=a["model"] or not entry["total_seconds"]>0):
            raise ValueError("Expected a complete dense run")
    for key in ("prompt","seed","width","height","fps","frames","steps"):
        if not a["settings"][key]==b["settings"][key]==ref["settings"][key]:
            raise ValueError(f"Unmatched {key}")
    if ref["settings"]["decoder"]!=b["settings"]["decoder"]:
        raise ValueError("Use the same decoder")
    for name,entry in ((video,ref),(trial,b)):
        if hashlib.sha256(Path("outputs",name+".mp4").read_bytes()).hexdigest()!=entry["encoded"]["sha256"]:
            raise ValueError("Video checksum mismatch")
    row=dict(original=original,trial=trial,reference_video=video,
             denoise_s=[a["denoise_seconds"],b["denoise_seconds"]],
             denoise_speedup=a["denoise_seconds"]/b["denoise_seconds"],
             trial_total_s=b["total_seconds"],latents={},
             identical_mp4=ref["encoded"]["sha256"]==b["encoded"]["sha256"],
             **rgb_error(video,trial))
    if not replay:
        row["original_total_s"]=a["total_seconds"]
        row["total_speedup"]=a["total_seconds"]/b["total_seconds"]
    for step in ("1000","757","522"):
        x,y=(np.load(Path(".cache/ports",name,step+".npy"),allow_pickle=False) for name in (original,trial))
        if x.shape!=y.shape or x.dtype!=y.dtype or not np.isfinite(y).all():
            raise ValueError("Invalid latents")
        row["latents"][step]=dict(equal=x.tobytes()==y.tobytes(),max_abs=float(np.max(np.abs(x-y))))
    return row


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("original")
    p.add_argument("trial")
    p.add_argument("--replay")
    args=p.parse_args()
    if any(not t or t==".." or Path(t).name!=t for t in (args.original,args.trial,args.replay) if t is not None):
        p.error("Expected basenames")
    result=verify(**vars(args))
    txt=json.dumps(result,allow_nan=False,indent=2)+"\n"
    Path("evidence",args.trial+"-dense-check.json").write_text(txt)
    print(txt)
    if not result["identical_rgb"] or not all(r["equal"] for r in result["latents"].values()):
        raise SystemExit("Exact parity failed")
