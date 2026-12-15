"""English MMS speech synthesis with a resident Metal vocoder."""
import os
os.environ.update(PYTORCH_ENABLE_MPS_FALLBACK="0",HF_HUB_OFFLINE="1")
import argparse
import json
from pathlib import Path
import wave

import torch
from transformers import VitsModel, AutoTokenizer
from metalport.portable import fastest, measure, quality
from metalport.runtime import session

PATH = Path(".cache/ports/tts")


class Vocoder(torch.nn.Module):
    def __init__(self, layer, dtype):
        super().__init__()
        self.layer = layer.to("mps",dtype=dtype)
        self.dtype = dtype

    def forward(self, x, speaker=None):
        if speaker is not None:
            raise ValueError("Expected a single-speaker vocoder")
        return self.layer(x.to("mps",dtype=self.dtype)).float()


def synthesize(args):
    tokenizer = AutoTokenizer.from_pretrained(PATH,local_files_only=True)
    samples = [tokenizer(s,return_tensors="pt") for s in (args.text,"One two three, ready to begin.")]
    rows,outputs = {},{}
    policies = [("cpu",None),("mps",torch.float32),("half",torch.float16)]
    for policy,dtype in (policies[-1:] if args.run else policies):
        model = VitsModel.from_pretrained(PATH,local_files_only=True,use_safetensors=True).eval()
        rate = model.config.sampling_rate
        if dtype is not None:
            model.decoder = Vocoder(model.decoder,dtype).eval()
        def predict(inputs):
            torch.random.default_generator.manual_seed(args.seed)
            return model(**inputs).waveform
        device = "cpu" if dtype is None else "mps"
        if args.run:
            outputs[policy] = predict(samples[0]).cpu()
            break
        y,row = measure(lambda:predict(samples[0]),device,5)
        alt = predict(samples[1]).cpu()
        if dtype is None:
            ref,second = y,alt
        checks = [quality(a,b,.01,lambda x,r: x.abs().max()>.01) for a,b in ((y,ref),(alt,second))]
        row.update(checks=checks,passed=all(x["passed"] for x in checks))
        rows[policy],outputs[policy] = row,y
        print(policy,row,flush=True)
        del model
    best = "half" if args.run else fastest(rows)
    wav = outputs[best].flatten()
    if not torch.isfinite(wav).all() or wav.abs().max()<.01:
        raise ValueError("Invalid waveform")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(args.output),"wb") as stream:
        stream.setparams((1,2,rate,0,"NONE",""))
        stream.writeframes((wav.clamp(-1,1)*32767).round().short().numpy().tobytes())
    report = dict(text=args.text,seed=args.seed,rate=rate,duration_s=wav.numel()/rate,policies=rows,selected=best)
    args.output.with_suffix(".json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text",default="The sun is setting behind the lighthouse. Waves break against the rocks below.")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--run",action="store_true",help="Use the validated FP16 vocoder without benchmarking")
    p.add_argument("--output",type=Path,default=Path("outputs/ports/lighthouse.wav"))
    torch.set_num_threads(4)
    with session("mps"):
        synthesize(p.parse_args())
