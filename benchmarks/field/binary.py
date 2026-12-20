"""Fifty non-overlapping SM89 file batches, with independent CPU oracles."""

import argparse
import json
import os
import re
import tempfile
from collections import defaultdict, Counter
from pathlib import Path

import torch
import metalport
from metalport import cupy_ops as cp
from metalport.compiler import use_compiler, fatbin, sass
from metalport.runtime import Unsupported
from metalport.benchmark import runtime_info
from benchmarks.compatibility.fetch import digest
from benchmarks.field import guards, held, numerical, oracles, reserve_checks
from benchmarks.field.ptx import fused_yuv
from benchmarks.field.build_fatbins import literal
from benchmarks.field.verify import read

PANELS = {
    "primary": (
        numerical.probes,
        numerical.layouts,
        numerical.voxels,
        oracles.operators,
    ),
    "reserve": (held.probes, reserve_checks.probes),
}
FORMATS = ("plain.fatbin", "mixed.fatbin", "packed.fatbin", "cubin", "native.fatbin")
# A larger total could conceal a regression on a previously accepted entry.
SM89_FINAL = {"primary": {55, 65, 159, 162, 165}, "reserve": {63}}
SM89_STORAGE = {
    "primary": {
        2,
        4,
        6,
        13,
        14,
        16,
        22,
        27,
        28,
        29,
        33,
        40,
        41,
        43,
        44,
        51,
        53,
        60,
        63,
        67,
        71,
        73,
        74,
        77,
        79,
        82,
        86,
        94,
        95,
        100,
        106,
        107,
        109,
        118,
        120,
        126,
        132,
        138,
        140,
        144,
        154,
        156,
        160,
        172,
        176,
        178,
        181,
        186,
        187,
        198,
    },
    "reserve": {
        10,
        11,
        22,
        23,
        25,
        27,
        31,
        33,
        35,
        43,
        52,
        55,
        57,
        58,
        61,
        65,
        68,
        75,
        77,
        81,
        82,
        91,
        95,
        96,
        103,
        123,
        127,
        133,
        145,
        147,
        151,
        161,
        163,
        165,
        167,
        169,
        179,
        185,
        189,
        190,
        197,
    },
}
SM89_FOLLOWUP = {
    "primary": {
        30,
        39,
        56,
        69,
        78,
        81,
        87,
        93,
        97,
        101,
        102,
        105,
        114,
        122,
        128,
        134,
        148,
        169,
        180,
        194,
    },
    "reserve": {36, 42, 71, 125, 149, 159},
}
SM89_BASELINE = {
    "primary": {
        0,
        1,
        3,
        5,
        7,
        8,
        9,
        10,
        11,
        12,
        15,
        17,
        18,
        19,
        20,
        21,
        25,
        26,
        31,
        34,
        35,
        36,
        37,
        42,
        45,
        46,
        47,
        48,
        49,
        50,
        52,
        54,
        57,
        58,
        59,
        61,
        62,
        64,
        66,
        68,
        70,
        72,
        75,
        76,
        80,
        83,
        84,
        88,
        89,
        90,
        91,
        92,
        96,
        98,
        99,
        103,
        104,
        108,
        110,
        112,
        113,
        115,
        116,
        117,
        121,
        123,
        125,
        127,
        129,
        130,
        131,
        136,
        137,
        139,
        141,
        142,
        143,
        145,
        147,
        149,
        150,
        151,
        152,
        153,
        157,
        158,
        161,
        163,
        164,
        166,
        167,
        168,
        170,
        171,
        173,
        174,
        175,
        177,
        179,
        182,
        183,
        184,
        185,
        188,
        189,
        191,
        192,
        193,
        196,
        197,
        199,
    },
    "reserve": {
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        12,
        13,
        14,
        17,
        18,
        19,
        20,
        21,
        24,
        26,
        28,
        29,
        32,
        34,
        37,
        38,
        39,
        40,
        41,
        44,
        46,
        47,
        48,
        49,
        50,
        51,
        53,
        54,
        56,
        59,
        62,
        64,
        66,
        67,
        69,
        70,
        72,
        73,
        74,
        76,
        78,
        79,
        80,
        83,
        84,
        86,
        87,
        88,
        89,
        92,
        93,
        94,
        97,
        98,
        99,
        100,
        102,
        104,
        106,
        108,
        110,
        111,
        112,
        114,
        115,
        116,
        117,
        118,
        119,
        121,
        122,
        124,
        126,
        128,
        129,
        130,
        131,
        132,
        134,
        136,
        137,
        138,
        139,
        140,
        141,
        142,
        143,
        144,
        146,
        148,
        150,
        152,
        153,
        154,
        156,
        158,
        160,
        162,
        164,
        166,
        168,
        170,
        171,
        172,
        173,
        174,
        175,
        176,
        177,
        178,
        180,
        181,
        182,
        183,
        184,
        186,
        187,
        188,
        191,
        192,
        193,
        194,
        195,
        196,
        198,
        199,
    },
}
STRIDE_CASES = {
    "primary": {23, 24, 32, 38, 85, 111, 119, 124, 133, 135, 146, 155, 190, 195},
    "reserve": {
        15,
        16,
        30,
        45,
        60,
        85,
        90,
        101,
        105,
        107,
        109,
        113,
        120,
        135,
        155,
        157,
    },
}


def snapshot(value):
    # Several generators reuse and overwrite storage after yielding.
    if torch.is_tensor(value):
        return value.clone()
    if type(value) is dict:
        return {k: snapshot(v) for k, v in value.items()}
    if type(value) in (tuple, list):
        return type(value)(map(snapshot, value))
    return value


def cases(panel, seed):
    tests = defaultdict(list)
    for j in range(2):
        torch.manual_seed(seed + j)
        for group in PANELS[panel]:
            for i, *args in group(j):
                if panel == "primary" and i == 71:
                    args[1] = {1: fused_yuv(args[0])}
                tests[i].append(snapshot(args))
    assert set(tests) == set(range(200)) and sum(map(len, tests.values())) == (
        402 if panel == "primary" else 404
    )
    return tests


def prepare(path, kind, state):
    before = state.counts["cupy/" + kind]
    mod = cp.RawModule(path=str(path))
    mod.compile()
    assert state.counts["cupy/" + kind] == before + 1
    (name,) = mod._kernels
    return mod.get_function(name)


def launch(op, state, panel, i, tests):
    checks = 0
    error = 0
    for args in tests:
        before = state.counts["compiler/llvm_metal"]
        error = max(error, numerical.check_launch(op.compiled, op, *args))
        assert state.counts["compiler/llvm_metal"] == before + 1
        inputs, outputs, grid, block, *extra = args
        for slot, member, cut in guards.cuts(inputs, outputs):
            guards.probe(
                i,
                inputs,
                grid,
                block,
                extra[0] if extra else 0,
                panel == "reserve",
                True,
                slot,
                member,
                cut,
                8,
                prepared=op,
            )
            checks += 1
    assert checks
    return dict(launches=len(tests), guards=checks, max_abs=error)


def tokens(data):
    return re.sub(rb"//[^\n]*", b"", data).split()


def field(root, ptx, state, panel, i, tests, ref):
    base = root / panel / str(i)
    asm = (ptx / panel / f"{i}.ptx").read_bytes()
    assert digest(asm) == ref["ptx"] and ref["id"] == i and ref["arch"] == 89
    elf = base.with_suffix(".cubin").read_bytes()
    row = dict(panel=panel, id=i, entry=ref["entry"], sha256={}, results={})
    for index, suffix in enumerate(FORMATS):
        path = base.with_suffix("." + suffix)
        payload = path.read_bytes()
        row["sha256"][suffix] = digest(payload)
        if suffix != "cubin":
            tag, raw = fatbin.unpack(payload, 131072)
            if index < 3:
                assert tag == "ptx" and tokens(raw) == tokens(asm)
            else:
                assert tag == "cubin" and raw == elf
        try:
            op = prepare(path, "fatbin_ptx" if index < 3 else "sass", state)
        except Unsupported as exc:
            if index < 3:
                raise
            row["results"][suffix] = dict(rejected=str(exc).splitlines()[0][:120])
            continue
        row["results"][suffix] = launch(op, state, panel, i, tests)
    bare, packed = (row["results"][k] for k in FORMATS[3:])
    if bare != packed:
        # The offline audit requires a matching control for both layouts.
        assert (panel, i) == ("primary", 150)
        assert bare == dict(packed, max_abs=bare["max_abs"])
        assert max(bare["max_abs"], packed["max_abs"]) <= 3e-5
    return row


def probe(root, state, i, tmp):
    path = root / "probes" / f"{i}.cubin"
    block = 16 * (1 + i % 8)
    n = 17 + i * 13
    grid = (n // block + 1,)
    tests = []
    for count in (n, n // 2):
        x = torch.full((n + 7,), -17, dtype=torch.int32)
        ref = x.clone()
        ref[:count] = literal(i)
        args = [count, x] if i % 2 else [x, count]
        tests.append((args, {i % 2: ref}, grid, (block,)))
    result = launch(prepare(path, "sass", state), state, "probe", i, tests)
    data = path.read_bytes()
    result["sha256"] = digest(data)
    # Keep the symbol, layout and launch unchanged, patch only the immediate
    # field in the constant instruction. The result must follow the bytes.
    old = literal(i).to_bytes(4, "little")
    # Blackwell contains secondary metadata with copies of machine
    # constants. Only mutate a native instruction in the entry itself.
    modern = data[8] == 8
    arch = data[49] if modern else data[48]
    header = sass._ELF.unpack_from(data)
    sections = list(sass._SECTION.iter_unpack(data[header[6] : header[5]]))
    info = sections[8 if modern else 6]
    text = sections[info[7]]
    start, length = text[4:6]
    half_literal = bytes.fromhex("3174" if modern else "3574")
    encodings = (b"\x02\x78", half_literal) if arch >= 90 else (b"\x02\x78",)
    (pos,) = (
        k + 4
        for k in range(start, start + length, 16)
        if data[k : k + 2] in encodings and data[k + 4 : k + 8] == old
    )
    # Change only mantissa bits in half-float materializations.
    new = literal(i) ^ (0x10135 if data[pos - 4 : pos - 2] == half_literal else 0x13579)
    changed = tmp / "changed.cubin"
    changed.write_bytes(data[:pos] + new.to_bytes(4, "little") + data[pos + 4 :])
    for _, outputs, *_ in tests:
        target = outputs[i % 2]
        target[target == literal(i)] = new
    result["changed"] = launch(
        prepare(changed, "sass", state), state, "probe", i, tests
    )
    # Exercise the actual instruction and parameter descriptors in every batch.
    store = bytes.fromhex("8673" if arch <= 75 else "8679")
    (store_pc,) = (
        i for i in range(start, start + length, 16) if data[i : i + 2] == store
    )
    record = data.rindex(bytes.fromhex("04170c00"), info[4], info[4] + info[5])
    for pos in (store_pc, record):
        bad = tmp / "bad.cubin"
        bad.write_bytes(data[:pos] + b"\xff" + data[pos + 1 :])
        try:
            cp.RawModule(path=str(bad))
        except Unsupported:
            continue
        raise AssertionError("Accepted corrupted instruction or ABI")
    result["corrupt_rejected"] = 2
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".cache/binary"))
    parser.add_argument("--ptx", type=Path, default=Path(".cache/ptx"))
    parser.add_argument("--seed", type=int, default=931250)
    a = parser.parse_args()
    if (
        not __debug__
        or not torch.backends.mps.is_available()
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        parser.error("Requires MPS, assertions and disabled implicit fallback")
    torch.set_num_threads(1)
    refs = {p: read("nvrtc" + ("-reserve" if p == "reserve" else "")) for p in PANELS}
    tests = {p: cases(p, a.seed) for p in PANELS}
    report = dict(
        software=runtime_info(torch),
        seed=a.seed,
        implicit_fallback=False,
        manifests=[r["manifest"] for r in refs.values()],
        rounds=[],
    )
    totals = Counter()
    with (
        tempfile.TemporaryDirectory() as tmp,
        torch.inference_mode(),
        use_compiler(),
        metalport.enable("mps") as state,
    ):
        for j in range(50):
            status = probe(a.root, state, j, Path(tmp))
            rows = []
            for panel in PANELS:
                for i in range(4 * j, 4 * j + 4):
                    try:
                        row = field(
                            a.root,
                            a.ptx,
                            state,
                            panel,
                            i,
                            tests[panel][i],
                            refs[panel]["rows"][i],
                        )
                    except Exception:
                        print("failed", j + 1, panel, i, flush=True)
                        raise
                    rows.append(row)
                    for suffix, value in row["results"].items():
                        if "rejected" not in value:
                            totals[suffix] += 1
                            totals["launches"] += value["launches"]
                            totals["guards"] += value["guards"]
            report["rounds"].append(dict(number=j + 1, probe=status, rows=rows))
            print(j + 1, dict(totals), flush=True)
    assert all(totals[k] == 400 for k in FORMATS)
    for batch in report["rounds"]:
        for row in batch["rows"]:
            if (
                row["id"]
                in SM89_BASELINE[row["panel"]]
                | STRIDE_CASES[row["panel"]]
                | SM89_FOLLOWUP[row["panel"]]
                | SM89_STORAGE[row["panel"]]
                | SM89_FINAL[row["panel"]]
            ):
                for kind in FORMATS[3:]:
                    assert "rejected" not in row["results"][kind], (
                        row["panel"],
                        row["id"],
                        kind,
                    )
    assert runtime_info(torch) == report["software"]
    report["field_totals"] = dict(totals)
    a.dest.parent.mkdir(parents=True, exist_ok=True)
    a.dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
