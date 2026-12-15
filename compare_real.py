"""Compare verified offline validation runs with a saved reference directory."""
import argparse
import json
from pathlib import Path

import numpy as np

from validate_real import MODELS, FLOW, digest, image


def compare(reference, run, models=MODELS):
    def read_result(folder):
        return json.loads((folder/"results.json").read_text())
    ref, observed = read_result(reference), read_result(run)
    assert ref["lock_sha256"] == observed["lock_sha256"]
    report = {}
    for name in models:
        suffix = ".flo" if name in FLOW else (".txt" if name=="nano" else ".png")
        a,b = [folder/(name+suffix) for folder in (reference,run)]
        for path,record in [(a,ref),(b,observed)]:
            model = record["models"][name]
            assert digest(path) == model["output_sha256"] and model["source_unchanged"]
            if record["device"]=="mps":
                probe = model["placement_check"]
                assert probe["mps_input_weight_output"] and probe["synchronized"] and not probe["implicit_fallback"]
        row = report[name] = dict(identical=digest(a)==digest(b))
        if name in FLOW:
            def flow(path):
                return np.fromfile(path,dtype="<f4",offset=12).reshape(-1,2).astype(float)
            error = np.linalg.norm(flow(a)-flow(b),axis=1)
            row.update(mean_epe=float(error.mean()),p99_epe=float(np.percentile(error,99)),max_epe=float(error.max()))
        elif name=="nano":
            row.update(observed["models"][name]["first_logits"])
            row["characters_generated"] = observed["models"][name]["checks"]["characters_generated"]
        else:
            delta = np.abs(image(a).astype(float)-image(b))
            row.update(changed_values=int((delta>0).sum()),values=delta.size,max_abs=float(delta.max()),
                       mean_abs=float(delta.mean()))
            if delta.any():
                row["psnr_db"] = float(10*np.log10(255**2/np.mean(delta**2)))
    return dict(reference_wheel=ref["wheel_sha256"],wheel=observed["wheel_sha256"],
                placement=observed["placement"],tuned=observed["tune_metal"],differences=report)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("--models",nargs="+",choices=MODELS,default=MODELS)
    args = p.parse_args()
    print(json.dumps(compare(args.reference,args.run,args.models),indent=2,allow_nan=False))
