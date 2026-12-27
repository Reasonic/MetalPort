"""Screen hypotheses with existing MetalPort measurements. No model or GPU needed."""

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2] / "evidence/engine"

# label, number of matching target matrices, input and output width, block bytes/elements.
LAYERS = {
    "q5_K:2048x12288": (30, 2048, 12288, 176, 256),
    "q8_0:4096x2048": (40, 4096, 2048, 34, 32),
    "q6_K:256x8192": (80, 256, 8192, 210, 256),
    "q8_0:8192x260": (80, 8192, 260, 34, 32),
    "q6_K:2048x248320": (1, 2048, 248320, 210, 256),
}


def budget(profile, pairs):
    result = {}
    for length in (16, 32):
        p = profile[str(length)]["phases"]
        prompt, verify = p["prompt/2048"], p["verification/4"]
        control = [
            r["direct"]["stats"]
            for r in pairs["pairs"]
            if r["direct"]["stats"]["fresh_n"] == length * 1024
        ]
        if len(control) != 5 or any(
            s["predicted_n"] != 1024 or s["cache_n"] for s in control
        ):
            raise ValueError("Unexpected reference workload")

        def med(k):
            return median(s[k] for s in control)

        prompt_share = prompt["components_ms"]["dense"] / prompt["mean_ms"]
        verify_share = verify["components_ms"]["dense"] / verify["mean_ms"]
        shapes = {}
        for name, (layers, k, n, block_bytes, block_n) in LAYERS.items():
            payload = layers * k * n * block_bytes // block_n
            v = verify["operations_ms"]["projection " + name]
            t = prompt["operations_ms"].get("projection " + name, 0)
            pp = t / prompt["mean_ms"] * med("prompt_ms")
            vv = v / verify["mean_ms"] * med("target_ms")
            shapes[name] = dict(
                one_pass_bytes=payload,
                verification_ms=v,
                prompt_ms=t,
                logical_GBs=payload / 1e6 / v,
                prompt_exposure_proxy_s=pp / 1000,
                verification_exposure_proxy_s=vv / 1000,
                fraction_to_save_3pct_alone=0.03 * med("wall_ms") / (pp + vv),
            )
        result[str(length)] = dict(
            phase_medians_ms={
                k: med(k) for k in ("wall_ms", "prompt_ms", "target_ms", "decode_ms")
            },
            sampled_prompt_dense_fraction=prompt_share,
            sampled_verify_dense_fraction=verify_share,
            sampled_prompt_only_matmul_fraction=prompt["standalone_dense_ms"]
            / prompt["mean_ms"],
            sampled_verify_only_matmul_fraction=verify["standalone_dense_ms"]
            / verify["mean_ms"],
            prompt_tps=med("prompt_tps"),
            decode_tps=med("decode_tps"),
            prompt_rate_if_dense_free=med("prompt_tps") / (1 - prompt_share),
            target_dense_only_reduction_to_90=(med("decode_ms") - 1023 / 90 * 1000)
            / (verify_share * med("target_ms")),
            shapes=shapes,
        )
    return result


if __name__ == "__main__":
    profile = json.loads((ROOT / "dense-expert-profile.json").read_text())
    pairs = json.loads((ROOT / "dense-expert-m5.json").read_text())["paired-vs-current"]
    print(json.dumps(budget(profile, pairs), indent=2))
