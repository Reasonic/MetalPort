"""Compare matched encoded FastWan runs. PSNR measures divergence, not prompt quality."""
import argparse
import hashlib
import json
from pathlib import Path
from compare_wan_mlx import load,rgb_error


def compare(original, trial):
    a,b = load(original),load(trial)
    for name,record in ((original,a),(trial,b)):
        if record.get("resumes") or record.get("decoder_only") or not record["total_seconds"]>0:
            raise ValueError(f"Expected fresh end-to-end run for {name}")
        data = Path("outputs",name+".mp4").read_bytes()
        if hashlib.sha256(data).hexdigest()!=record["encoded"]["sha256"]:
            raise ValueError(f"Video changed since benchmark for {name}")
    for key in ("width","height","frames","fps","steps","prompt","seed"):
        if a["settings"][key]!=b["settings"][key]:
            raise ValueError(f"Unmatched {key}")
    if a["model"]!=b["model"]:
        raise ValueError("Unmatched model")
    def seconds(record,stage):
        if stage=="denoise" and "denoise_seconds" in record:
            return record["denoise_seconds"]
        val=record["stages"][stage]
        return val["seconds"] if isinstance(val,dict) else val
    row=dict(original=original,trial=trial,reference_s=a["total_seconds"],trial_s=b["total_seconds"],
             speedup=a["total_seconds"]/b["total_seconds"],
             mean_rgb_change=[r["encoded"]["mean_delta"] for r in (a,b)],
             **rgb_error(original,trial))
    for stage in ("denoise","decode"):
        row[stage+"_speedup"]=seconds(a,stage)/seconds(b,stage)
    return row


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("original")
    p.add_argument("trial")
    args=p.parse_args()
    if any(Path(s).name!=s or not s or s==".." for s in (args.original,args.trial)):
        p.error("Expected basenames")
    result=compare(args.original,args.trial)
    out=json.dumps(result,indent=2,allow_nan=False)+"\n"
    Path("evidence",args.trial+"-comparison.json").write_text(out)
    print(out)
