"""Fresh, direct, text-only Muse trials with one identical native request harness."""
from argparse import Namespace
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile

from metalport.gguf import backend, orders
from metalport.gguf.benchmark import digest
from metalport.gguf.engine import WORKER, LIBS
from metalport.gguf.engine_benchmark import summarize

MODEL = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
REV = "916bf4e6737f6e99751310a7d4c569f21da516aa"
SHA = "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"
COUNT = 128
CTX = 34816
CASES = {"code": 2048, "orders": 16384, "source": 32768}
RATES = ("prompt_tps", "decode_tps", "first_ms", "wall_ms", "peak_rss_bytes")
DIGESTS = ("input_sha256", "tokens_sha256", "text_sha256", "scores_sha256")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prepare(root, model, check):
    binary = backend.check_binary(root / "control/stock", stock=True)
    args = Namespace(server=binary, model=model, cpu_ple=True, context=CTX)
    with TemporaryFile() as log, orders.server(args, backend.PROFILE, log) as (request, _):
        text = (root / "src/ggml/src/ggml.c").read_text()
        ids = {k: orders.order_prompt(request, n) if k == "orders"
               else orders.source_prompt(request, text, n) for k, n in CASES.items()}
        check(240)
        reference = orders.measure(request, ids["code"], 32)
    return ids, reference


def validate_sample(row, n):
    stats = row["stats"]
    require(stats["cache_n"] == stats["draft_n"] == stats["depth"] == 0 and
            stats["prompt_n"] == stats["fresh_n"] == n and stats["predicted_n"] == COUNT and
            stats["predictor"] == "direct" and stats["fallback"] == "", "Changed direct work")
    require(all(math.isfinite(stats[k]) and stats[k] > 0 for k in RATES), "Invalid timing")
    require(all(isinstance(row[k], str) and len(row[k]) == 64 and
                all(ch in "0123456789abcdef" for ch in row[k]) for k in DIGESTS), "Missing digest")


def report(rows, n):
    require(0 < len(rows) <= 5, "Expected 1 to 5 pairs")
    samples = []
    ref = rows[0]["stock"]
    for i, pair in enumerate(rows):
        require(pair["round"] == i and pair["order"] ==
                (["lab", "stock"] if i % 2 else ["stock", "lab"]), "Run order mismatch")
        for side in ("stock", "lab"):
            r = pair[side]
            validate_sample(r, n)
            for k in DIGESTS:
                require(r[k] == ref[k], "Changed " + k)
            require(r["stats"]["prompt_ends"] == ref["stats"]["prompt_ends"], "Batch mismatch")
        samples.append({dst: {"request_ms": pair[src]["stats"]["wall_ms"]}
                        for src, dst in (("stock", "direct"), ("lab", "candidate"))})
    rates = {s: {k: median(p[s]["stats"][k] for p in rows) for k in RATES}
             for s in ("stock", "lab")}
    return {**summarize(samples), "pairs": len(rows), "rates": rates}


def invoke(folder, model, ids, *, probe_first=False, first_only=False):
    # Both runs use the same worker. Only the independently validated library
    # directories differ. A fresh worker excludes previous KV and prefix reuse.
    env = {k:v for k,v in os.environ.items() if not k.startswith(("MP_", "LLAMA_", "DYLD_"))}
    def req(tokens, count):
        return json.dumps(dict(ids=tokens, max_tokens=count, cache_mb=0, predictor="direct",
                               audit=True, stop_eos=False)) + "\n"
    require(not (first_only and probe_first), "Choose a single score probe")
    data = req(ids[:64], 4) + req(ids, 1 if first_only else COUNT)
    if probe_first:
        data += req(ids, 1)
    proc = subprocess.run([folder / WORKER, model, str(CTX), "3", "none"], env=env,
                          input=data, text=True, capture_output=True, timeout=300)
    lines = [json.loads(x) for x in proc.stdout.splitlines()]
    if proc.returncode or len(lines) != 3 + int(probe_first):
        err = (lines[-1].get("error") if lines else None) or proc.stderr[-350:]
        raise RuntimeError("Direct Muse worker failed: " + str(err))
    caps, warm, result = lines[:3]
    require(caps["architecture"] == "muse-glimmer" and caps["plugin"] == "none" and
            not caps["mtp"] and caps["protocol"] == 2, "Wrong model or proposal path")
    if first_only:
        stats = result["stats"]
        require(len(warm["tokens"]) == 4 and result["input_ids"] == ids and
                stats["cache_n"] == stats["draft_n"] == stats["depth"] == 0 and
                stats["fresh_n"] == stats["prompt_n"] == len(ids) and
                stats["predictor"] == "direct" and stats["fallback"] == "" and
                stats["predicted_n"] == len(result["tokens"]) == 1, "Invalid first row")
        score = result["scores_sha256"]
        require(len(score) == 64 and all(c in "0123456789abcdef" for c in score),
                "Invalid first score digest")
        return dict(input_sha256=digest(ids), first_score_sha256=score,
                    first_token=result["tokens"][0], prompt_ends=stats["prompt_ends"])
    require(len(warm["tokens"]) == 4 and result["input_ids"] == ids and
            len(result["tokens"]) == COUNT, "Wrong input or output size")
    row = dict(stats=result["stats"], input_sha256=digest(ids), tokens_sha256=digest(result["tokens"]),
               first32_sha256=digest(result["tokens"][:32]), scores_sha256=result["scores_sha256"],
               text_sha256=hashlib.sha256(result["text"].encode()).hexdigest(), capabilities=caps)
    validate_sample(row, len(ids))
    if probe_first:
        first = lines[-1]
        require(first["input_ids"] == ids and first["tokens"] == result["tokens"][:1] and
                first["stats"]["cache_n"] == 0, "Single-row replay mismatch")
        row["first_score_sha256"] = first["scores_sha256"]
    return row


def benchmark(root, key, save, read, check, log, *, schedule_only=False):
    check(600)
    model = root / "models" / MODEL
    require(backend.sha(model) == SHA, "Wrong Muse revision")
    candidate = "museSubmit48" if schedule_only else "np2earlycommit"
    lab = root / ("build-" + candidate) / "packed"
    backend.check_binary(lab, stock=False)
    if schedule_only:
        checked = read("muse-layout-"+candidate)["manifest"]
    else:
        checked = read("pairs-" + candidate)[0]["candidate"]["manifest"]
        require(read("transfer-" + candidate)["decision"] == "eligible", "Unqualified build")
    log(key, "stock template and greedy reference")
    ids, ref = prepare(root, model, check)
    with TemporaryDirectory(dir=root) as tmp:
        stock = Path(tmp) / "stock"
        shutil.copytree(root / "control/stock", stock, symlinks=True)
        require(not (stock / WORKER).exists() and not (stock / WORKER).is_symlink(), "Unexpected worker")
        shutil.copy2(lab / WORKER, stock)
        backend.check_binary(stock, stock=True)
        paths = dict(stock=stock, lab=lab)
        builds = {s: {k:backend.sha(path/k) for k in (*LIBS,WORKER)} for s,path in paths.items()}
        require(builds["lab"] == checked and builds["stock"][WORKER] == checked[WORKER],
                "Mismatched harness")
        if schedule_only:
            require({k for k in checked if checked[k] != builds["stock"][k]} ==
                    {"libggml-metal.1.dylib"}, "Unexpected schedule comparison")
        for name, n in CASES.items():
            tag = key + "-" + name
            meta = dict(model_sha256=SHA, revision=REV, context=CTX, builds=builds, candidate=candidate,
                        input_sha256=digest(ids[name]), count=COUNT, server_prefix=ref["tokens_sha256"])
            record = read(tag, dict(meta=meta, pairs=[]))
            require(record["meta"] == meta and len(ids[name]) == n, "Fixture or build changed")
            rows = record["pairs"]
            if rows:
                report(rows,n)
            for i in range(len(rows),5):
                order = ["lab","stock"] if i%2 else ["stock","lab"]
                pair = dict(round=i, order=order)
                check(700)
                for side in order:
                    check(350)
                    log(key,name,i,side)
                    pair[side] = invoke(paths[side], model, ids[name])
                if name == "code":
                    require(pair["stock"]["first32_sha256"] == ref["tokens_sha256"],
                            "Stock library and official server prefix differ")
                try:
                    summary = report(rows+[pair], n)
                except ValueError:
                    save(tag+"-rejected",dict(meta=meta,pair=pair))
                    raise
                rows.append(pair)
                record["summary"] = summary
                save(tag,record)
                log(key,name,i,summary["median_savings_pct"])
