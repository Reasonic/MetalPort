"""Run pinned language, vision, multimodal and speech checkpoints on MPS."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import traceback

os.environ.update(PYTORCH_ENABLE_MPS_FALLBACK="0",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import transformers as hf

from metalport.portable import prepare, measure, quality, fastest
from metalport.runtime import session

ROOT = Path(".cache/ports")
MODELS = {
    "classify":"AutoModelForImageClassification", "objects":"AutoModelForObjectDetection",
    "depth":"AutoModelForDepthEstimation", "seg":"AutoModelForSemanticSegmentation",
    "minilm":"AutoModel","siglip":"SiglipModel","wav":"AutoModelForCTC",
    "whisper":"WhisperForConditionalGeneration","qwen":"AutoModelForCausalLM",
}
VISION = ("classify","objects","depth","seg","siglip")
LABELS = ["a photo of cats","a photo of a car","a photo of a dog","a photo of a mountain"]


def audio(path,index=0):
    if path:
        source = ["-i",str(path)]
        raw = None
    else:
        import pyarrow.parquet as pq
        raw = pq.read_table(ROOT/"speech/speech.parquet",columns=["audio"])["audio"][index].as_py()["bytes"]
        source = ["-i","pipe:0"]
    buf = subprocess.run(["ffmpeg","-nostdin","-loglevel","error",*source,"-ac","1","-ar","16000",
                          "-f","f32le","pipe:1"],input=raw,capture_output=True,check=True).stdout
    return np.frombuffer(buf,dtype="<f4").copy()


def fixture(name,args):
    path = ROOT/name
    if name in VISION:
        image = Image.open(args.image or ROOT/"image/cats.png").convert("RGB")
        if name=="siglip":
            proc = hf.SiglipProcessor.from_pretrained(path,local_files_only=True,use_fast=False)
            return proc,proc(text=args.labels or LABELS,images=image,padding="max_length",
                             truncation=True,return_tensors="pt")
        proc = hf.AutoImageProcessor.from_pretrained(path,local_files_only=True,use_fast=False)
        return proc,proc(images=image,return_tensors="pt")
    if name in ("wav","whisper"):
        proc = hf.AutoProcessor.from_pretrained(path,local_files_only=True)
        wave = audio(args.audio,getattr(args,"index",0))
        if not 0<len(wave)<=480000:
            raise ValueError("Use a nonempty clip of at most 30 seconds")
        return proc,proc(wave,sampling_rate=16000,return_tensors="pt",return_attention_mask=name=="whisper")
    tok = hf.AutoTokenizer.from_pretrained(path,local_files_only=True)
    if name=="minilm":
        texts = args.text or ["Two kittens are sleeping.","A pair of cats are resting.",
                              "The train leaves at noon.","A plane flies above the clouds."]
        return tok,tok(texts,padding=True,truncation=True,max_length=256,return_tensors="pt")
    prompt = (args.text or ["What is the capital of Japan? Answer in one sentence."])[0]
    text = tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True)
    return tok,tok(text,return_tensors="pt")


def forward(name,model,data,cache=True):
    if name in ("qwen","whisper"):
        length = 32 if name=="qwen" else 96
        result = model.generate(**data,do_sample=False,max_new_tokens=length,use_cache=cache)
        return result[:,data["input_ids"].shape[1]:] if name=="qwen" else result
    res = model(**data)
    if name=="depth":
        return res.predicted_depth
    if name=="minilm":
        mask = data["attention_mask"].unsqueeze(-1)
        return F.normalize((res.last_hidden_state.float()*mask).sum(1)/mask.sum(1).clamp_min(1),dim=-1)
    if name=="siglip":
        return res.logits_per_image
    if name=="objects":
        return torch.cat([res.logits,res.pred_boxes],dim=-1)
    return res.logits


def detect(x):
    scores,ids = x[0,:,:-4].softmax(-1)[:,:-1].max(-1)
    mask = scores>.5
    return ids[mask],scores[mask],x[0,mask,-4:]


def acceptable(name,x,ref,proc):
    if name=="objects":
        a,_,b = detect(x)
        c,_,d = detect(ref)
        return torch.equal(a,c) and torch.allclose(b,d,atol=.01,rtol=0)
    if name=="seg":
        return (x.argmax(1)==ref.argmax(1)).float().mean()>=.99
    if name=="depth":
        return F.cosine_similarity(x.flatten(),ref.flatten(),dim=0)>.999
    if name=="minilm":
        return F.cosine_similarity(x,ref).min()>.999
    if name=="wav":
        return proc.batch_decode(x.argmax(-1))==proc.batch_decode(ref.argmax(-1))
    return torch.equal(x.argmax(-1),ref.argmax(-1))


def describe(name,y,proc,config,args,out):
    y = y.float() if y.is_floating_point() else y
    if name=="wav":
        # CTC must collapse repeats before discarding blank tokens.
        return proc.batch_decode(y.argmax(-1))[0]
    if name in ("whisper","qwen"):
        return proc.batch_decode(y,skip_special_tokens=True)[0]
    if name=="objects":
        ids,scores,boxes = detect(y)
        return [dict(label=config.id2label[int(i)],score=float(s),normalized_cxcywh=b.tolist())
                for i,s,b in zip(ids,scores,boxes)]
    if name in ("seg","depth"):
        if name=="depth":
            z=y[0]
            arr=((z-z.min())/(z.max()-z.min()).clamp_min(1e-8)*255).byte().numpy()
        else:
            arr=y[0].argmax(0).byte().numpy()
        Image.fromarray(arr).save(out.with_suffix(".png"))
        if name=="seg":
            return {int(i):config.id2label[int(i)] for i in np.unique(arr)}
        np.save(out.with_suffix(".npy"),y[0].numpy())
        return dict(min=float(z.min()),max=float(z.max()),shape=list(z.shape))
    if name=="minilm":
        np.save(out.with_suffix(".npy"),y.numpy())
        return (y[:1]@y.T)[0].tolist()
    if name=="siglip":
        return dict(zip(args.labels or LABELS,y.sigmoid()[0].tolist()))
    return config.id2label[int(y.argmax(-1).item())]


def run(name,args):
    proc,data = fixture(name,args)
    cls = getattr(hf,MODELS[name])
    path = ROOT/name
    report = dict(task=name,torch=torch.__version__,transformers=hf.__version__,
                  input_shapes={k:list(v.shape) for k,v in data.items()},policies={})
    rows = report["policies"]
    dest = args.output/name
    dest.parent.mkdir(exist_ok=True,parents=True)
    if args.run:
        saved = json.loads(Path("evidence",f"port-{name}.json").read_text())
        policies = [saved["selected"]]
    else:
        policies = ["cpu","mps","half"]
        if name in VISION:
            policies += ["layout","half_layout"]
        if name in ("qwen","whisper","wav"):
            policies += ["bf16"]
        if name in ("wav","objects","depth"):
            policies += ["linear16","conv16"]
        if name=="whisper":
            policies.append("conv16")
        if name in ("minilm","qwen"):
            policies += ["mlx16","mlx8"]
    outputs = {}
    checks = []
    references = []
    if not args.run and name in ("qwen","whisper"):
        for i,text in enumerate(["What is 15 plus 27? Answer with just the number.",
                                 "Name three primary colors. Use a short list."],1):
            extra = argparse.Namespace(**vars(args))
            extra.index,extra.text = i,[text]
            checks.append(fixture(name,extra)[1])
    for policy in policies:
        gc.collect()
        torch.mps.empty_cache()
        try:
            if policy.startswith("mlx"):
                from text_mlx import candidate
                config = hf.AutoConfig.from_pretrained(path,local_files_only=True)
                y,row = candidate(name,path,data,int(policy[3:]),0 if args.run else args.repeats)
            else:
                net = cls.from_pretrained(path,local_files_only=True,use_safetensors=True,dtype=torch.float32).eval()
                config = net.config
                net,inp = prepare(net,data,policy)
                if args.run:
                    y = forward(name,net,inp).cpu()
                else:
                    device = "cpu" if policy=="cpu" else "mps"
                    y,row = measure(lambda:forward(name,net,inp),device,args.repeats)
            if args.run:
                if not torch.isfinite(y).all():
                    raise ValueError("Nonfinite result")
                result = describe(name,y,proc,config,args,dest)
                dest.with_suffix(".json").write_text(json.dumps(result,indent=2)+"\n")
                print(name,result,flush=True)
                return
            if policy=="cpu":
                ref = y
            limit = .02 if name in ("wav","depth","seg","objects") else .01
            row.update(quality(y,ref,limit,lambda a,b:acceptable(name,a,b,proc)))
            if checks:
                row["additional_exact_matches"] = []
                for i,other in enumerate(checks):
                    if policy.startswith("mlx"):
                        out,_ = candidate(name,path,other,int(policy[3:]),0)
                    else:
                        sample = {k:v.to(device=net.device,dtype=net.dtype if v.is_floating_point() else v.dtype)
                                  for k,v in other.items()}
                        out = forward(name,net,sample).cpu()
                    if policy=="cpu":
                        references.append(out)
                    row["additional_exact_matches"].append(torch.equal(out,references[i]))
                row["passed"] = row["passed"] and all(row["additional_exact_matches"])
            if name=="whisper" and policy in ("half","bf16"):
                row["passed"] = False
                row["reason"] = "Full reduced precision failed a transcript regression on this checkpoint"
            if row["passed"]:
                outputs[policy]=y
            rows[policy]=row
            print(name,policy,round(row["median_ms"],2),row["passed"],row.get("relative_l2"),flush=True)
        except (RuntimeError,NotImplementedError,ValueError,TypeError) as exc:
            if policy=="cpu" or args.run:
                raise
            rows[policy] = dict(passed=False,reason=str(exc)[:550])
            print(name,policy,str(exc)[:240],flush=True)
        finally:
            net = inp = None
    best = fastest(rows)
    report["selected"] = best
    report["result"] = describe(name,outputs[best],proc,config,args,dest)
    report["cpu_speedup"] = rows["cpu"]["median_ms"]/rows[best]["median_ms"]
    if rows["mps"].get("passed"):
        report["mps_speedup"] = rows["mps"]["median_ms"]/rows[best]["median_ms"]
    Path("evidence",f"port-{name}.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("selected",best,str(report["result"])[:140],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models",nargs="+",choices=MODELS)
    parser.add_argument("--run",action="store_true",help="Use measured Metal policy without benchmarking")
    parser.add_argument("--repeats",type=int,default=5)
    parser.add_argument("--output",type=Path,default=Path("outputs/ports"))
    parser.add_argument("--image",type=Path)
    parser.add_argument("--labels",nargs="+")
    parser.add_argument("--text",nargs="+")
    parser.add_argument("--audio",type=Path)
    args = parser.parse_args()
    if not args.run and any((args.image,args.text,args.audio,args.labels)):
        parser.error("Use --run for custom inputs to preserve benchmark records")
    torch.set_num_threads(4)
    failed = []
    with session("mps"):
        for name in args.models:
            try:
                run(name,args)
            except Exception:
                traceback.print_exc()
                failed.append(name)
            gc.collect()
            torch.mps.empty_cache()
    if failed:
        raise SystemExit(f"Failed tasks: {failed}")
