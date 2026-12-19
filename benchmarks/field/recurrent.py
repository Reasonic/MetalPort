"""Check pretrained Mamba2 token streams against full-sequence execution."""

import argparse
import json
import os
from pathlib import Path
import sys

import torch
import transformers

import metalport
from metalport.benchmark import runtime_info
from validation.round28.run import B, SRC, MODEL, REV, WEIGHT_REV, verify
from .graph_generate import PROMPTS
from .cache_decode import compare


def _diagnose(net, cache_type, cases, history, member, packed, isolated, layers):
    """Separate prefill boundaries from changes in batch size at a close vote."""
    lengths = [x.size(1) for x in cases]
    steps = len(history)
    joined = cache_type(sum(lengths) + steps, len(cases))
    states = [cache_type(n + steps, 1) for n in lengths]
    scores = [
        net(x, inference_params=state).logits[:, -1:]
        for x, state in zip(cases, states, strict=True)
    ]
    # Start from separate forward passes. Change only the batch grouping
    # of the continued computation. Replay the same teacher-forced tokens.
    for j in range(layers):
        joined.key_value_memory_dict[j] = tuple(
            torch.cat([state.key_value_memory_dict[j][slot] for state in states])
            for slot in (0, 1)
        )
    batched = torch.cat(scores)
    for t, tokens in enumerate(history):
        joined.seqlen_offset = sum(lengths) + t
        batched = net(tokens, inference_params=joined).logits
    prefix = torch.cat([cases[member], *(t[member : member + 1] for t in history)], 1)
    full = net(prefix).logits[0, -1]

    def best(x):
        values, ids = x.flatten().float().topk(2)
        return dict(ids=ids.tolist(), logits=values.tolist())

    return dict(
        step=steps,
        member=member,
        packed=best(packed[member]),
        isolated=best(isolated[member]),
        rebatched=best(batched[member]),
        full=best(full),
    )


def packed_case(net, cache_type, cases, index, steps, layers):
    """Compare packed prefill plus batched continuation to isolated streams."""
    lengths = [x.shape[1] for x in cases]
    bounds = torch.tensor([0, *lengths], dtype=torch.int32, device="mps").cumsum(
        0, dtype=torch.int32
    )
    labels = torch.cat(
        [torch.full_like(case, i, dtype=torch.int32) for i, case in enumerate(cases)], 1
    )
    batch = len(cases)
    packed = cache_type(sum(lengths) + steps, batch)
    individual = [cache_type(length + steps, 1) for length in lengths]
    output = net(
        torch.cat(cases, 1), inference_params=packed, seq_idx=labels, cu_seqlens=bounds
    ).logits
    gold = [
        net(x, inference_params=state).logits for x, state in zip(cases, individual)
    ]
    prefill = compare(output, torch.cat(gold, 1))
    current = torch.cat([part[:, -1:] for part in output.split(lengths, dim=1)])
    errors = [0.0, 0.0]
    matches = 0
    relative = 0.0
    history = []
    differences = []
    for step in range(steps + 1):
        target = torch.cat([part[:, -1:] for part in gold])
        relative = max(relative, compare(current, target))
        tokens = target.argmax(-1)
        same = current.argmax(-1) == tokens
        matches += int(same.sum())
        if matches != (step + 1) * batch and not differences:
            member = int((~same).nonzero()[0, 0])
            differences.append(
                _diagnose(
                    net, cache_type, cases, history, member, current, target, layers
                )
            )
        if step in (0, steps):
            for slot in (0, 1):

                def flat(state):
                    return torch.cat(
                        [
                            state.key_value_memory_dict[j][slot].flatten(1)
                            for j in range(layers)
                        ],
                        dim=1,
                    )

                errors[slot] = max(
                    errors[slot],
                    compare(
                        flat(packed), torch.cat([flat(state) for state in individual])
                    ),
                )
        if step == steps:
            break
        history.append(tokens)
        packed.seqlen_offset = sum(lengths) + step
        current = net(tokens, inference_params=packed).logits
        gold = []
        for i, state in enumerate(individual):
            state.seqlen_offset = lengths[i] + step
            gold.append(net(tokens[i : i + 1], inference_params=state).logits)
    return dict(
        index=index,
        lengths=lengths,
        batch=batch,
        matched=matches,
        total=batch * (steps + 1),
        relative=relative,
        prefill=prefill,
        conv=errors[0],
        ssm=errors[1],
        first_difference=differences[0] if differences else None,
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--seed", type=int, default=185019)
    p.add_argument(
        "--case", type=int, help="Replay one packed batch at the original RNG offset"
    )
    p.add_argument(
        "--trials", type=int, default=8, help="Random batches after the prompts"
    )
    p.add_argument(
        "--packed",
        action="store_true",
        help="Pack unequal prompts and resume their independent states",
    )
    args = p.parse_args()
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert 1 <= args.steps <= 256 and args.trials >= 0
    if args.case is not None and not (args.packed and 0 <= args.case < args.trials + 2):
        p.error("--case requires a valid zero-based packed batch index")
    verify()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    sys.path.insert(0, str(SRC))
    with metalport.enable("mps", root=SRC) as active:
        from mamba_ssm.models.config_mamba import MambaConfig
        from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
        from mamba_ssm.utils.generation import InferenceParams
        from tokenizers import Tokenizer

        config = MambaConfig(**json.loads((B / "config.json").read_bytes()))
        net = MambaLMHeadModel(config).eval()
        net.load_state_dict(
            torch.load(B / "pytorch_model.bin", map_location="cpu", weights_only=True),
            strict=True,
        )
        net.to("mps")
        tok = Tokenizer.from_file(str(B / "EleutherAI/gpt-neox-20b/tokenizer.json"))
        cases = [torch.tensor(tok.encode(t).ids, device="mps")[None] for t in PROMPTS]
        if args.packed:
            runs = [cases[i : i + 4] for i in (0, 4)]
            runs.extend(
                [
                    torch.randint(
                        10,
                        config.vocab_size,
                        (1, 1 + (i * 29 + j * 13) % 83),
                        device="mps",
                    )
                    for j in range(2 + i % 4)
                ]
                for i in range(args.trials)
            )
            rows = []
            for i, pack in enumerate(runs):
                if args.case is not None and i != args.case:
                    continue
                row = packed_case(
                    net, InferenceParams, pack, i, args.steps, config.n_layer
                )
                rows.append(row)
                print(row, flush=True)
            calls = dict(active.counts)
            for name in (
                "causal_conv1d/varlen",
                "causal_conv1d/packed",
                "grouped_scan/packed",
            ):
                assert calls[name] == len(rows) * config.n_layer
        else:
            cases.extend(
                torch.randint(
                    10, config.vocab_size, (i % 3 + 1, (i * 17) % 96 + 1), device="mps"
                )
                for i in range(args.trials)
            )
            rows = []
            for i, ids in enumerate(cases):
                b, n = ids.shape
                incremental = InferenceParams(n + args.steps, b)
                scores = [net(ids, inference_params=incremental).logits]
                chunks = [ids]
                for step in range(args.steps):
                    incremental.seqlen_offset = n + step
                    chunks.append(scores[-1][:, -1].argmax(-1, keepdim=True))
                    scores.append(net(chunks[-1], inference_params=incremental).logits)
                tokens = torch.cat(chunks, 1)
                actual = torch.cat(scores, 1)
                full = net(tokens).logits
                bulk = InferenceParams(n + args.steps, b)
                prefill = net(tokens, inference_params=bulk).logits
                assert actual.is_mps and torch.isfinite(actual).all()
                errors = []
                for slot in range(2):

                    def flattened(state):
                        return torch.cat(
                            [
                                state.key_value_memory_dict[j][slot].flatten()
                                for j in range(config.n_layer)
                            ]
                        )

                    errors.append(compare(flattened(incremental), flattened(bulk)))
                choices = full[:, n - 1 :].argmax(-1)
                matches = int((choices == actual[:, n - 1 :].argmax(-1)).sum())
                row = dict(
                    index=i,
                    batch=b,
                    prompt=n,
                    matched=matches,
                    total=choices.numel(),
                    relative=compare(actual, full),
                    prefill=compare(prefill, full),
                    conv=errors[0],
                    ssm=errors[1],
                )
                rows.append(row)
                print(row, flush=True)
            calls = dict(active.counts)
            assert calls["causal_conv1d/prefill"] == 2 * len(rows) * config.n_layer
            assert (
                calls["causal_conv1d/update"] == len(rows) * args.steps * config.n_layer
            )
            assert calls["ssd_split/torch"] == len(rows) * config.n_layer
    data = dict(
        model=MODEL,
        revision=WEIGHT_REV,
        source=REV,
        software=runtime_info(torch),
        transformers=transformers.__version__,
        seed=args.seed,
        steps=args.steps,
        packed=args.packed,
        fallback=False,
        rows=rows,
        calls=calls,
    )
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    assert all(
        r["matched"] == r["total"]
        and max(r[k] for k in ("conv", "ssm", "prefill", "relative")) < 1e-3
        for r in rows
    )


if __name__ == "__main__":
    main()
