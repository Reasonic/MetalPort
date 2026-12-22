"""Binary module import without a CUDA toolkit, driver or cached field data."""

import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest

import torch
import metalport
from metalport import cupy_ops as cp
from metalport.compiler import fatbin, sass, use_compiler
from metalport.runtime import Unsupported

PTX = b""".version 8.5
.target sm_89
.address_size 64
.visible .entry store(.param .u64 out)
{
.reg .b64 %rd<3>;
ld.param.u64 %rd1, [out];
cvta.to.global.u64 %rd2, %rd1;
st.global.u32 [%rd2], 42;
ret;
}
"""


def envelope(*images):
    body = b"".join(images)
    return struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(body)) + body


def image(text=PTX, compress=False):
    raw = text + b"\0"
    block = bytes([0xF0, len(raw) - 15]) + raw if compress else raw
    size = (len(block) + 7) & ~7
    return struct.pack(
        "<HHIQIIHHIIIQQQQQ",
        1,
        257,
        80,
        size,
        len(block) if compress else 0,
        64,
        5,
        8,
        89,
        0,
        0,
        0x2011 if compress else 17,
        0,
        len(raw) if compress else 0,
        72,
        0,
    ) + block.ljust(size, b"\0")


def cubin(
    immediate=42,
    *,
    arithmetic=(),
    loop=False,
    record=False,
    early=False,
    nested=False,
    helper=None,
    required_block=None,
):
    """Minimal ELF fixture. SASS stores an immediate at each in-bounds index."""
    words = [
        (0x0A0000017A02, 0xF00),  # stack setup
        (0x27919, 0x2500),
        (0x37919, 0x2100),  # S2R
        (0x02027A24, 0x078E0203),  # IMAD
        (0x5A0002007A0C, 0x03F06070),  # ISETP
        (0x094D, 0x03800000),  # @P0 EXIT
        (0x400037802, 0xF00),  # MOV stride
        (0x460000047AB9, 0xA00),  # ULDC
        (immediate << 32 | 0x57802, 0xF00),
        (0x580002027625, 0x078E0203),  # IMAD.WIDE
        (0x0502007986, 0xC101904),  # STG
        (0x794D, 0x03800000),
        (0xFFFFFFF000007947, 0x0383FFFF),
    ] + [(0x7918, 0)] * 3
    if loop:
        words[4] = (0x5A0002007A0C, 0x03F06270)
        words[9:] = [
            (0x580002067625, 0x078E0203),  # R6:R7 = ptr + 4 * R2
            (0x0506007986, 0xC101904),
            (0x02027A10, 0x07FFE0FF),  # R2 += blockDim.x
            words[4],
            (0xFFFFFFB000008947, 0x0383FFFF),  # @!P0 BRA 0x90
            *words[11:13],
        ]
    if nested:
        assert loop and not (record or early or arithmetic)
        # A store before the inner loop makes failure rollback observable.
        # The final store must use the value carried around the inner loop.
        words[11:11] = [
            (0x47802, 0xF00),  # MOV R4, 0
            (0x104047810, 0x7FFE0FF),  # IADD3 R4, R4, 1
            (0x30400780C, 0x3F26270),  # ISETP.GE P1, R4, 3
            (0xFFFFFFD000009947, 0x383FFFF),  # @!P1 BRA 12
            (0x406007986, 0xC101904),  # STG [R6], R4
        ]
        words[18] = (0xFFFFFF6000008947, 0x383FFFF)  # @!P0 BRA 9
        words.extend([(0x7918, 0)] * 3)
    if arithmetic:
        assert len(arithmetic) <= 4
        words[8:9] = arithmetic
        words = words[:16]
    if record:
        assert not (loop or arithmetic)
        words[4] = (0x5C0002007A0C, 0x03F06270)  # last word in a 12-byte record
    if early:
        assert not (loop or arithmetic)
        words[9:9] = [(0xFF0500720B, 0x03F04000), (0x094D, 0x03800000)]
        words = words[:16]
    strings = b"\0put\0"
    if helper is not None:
        assert not (arithmetic or loop or record or early)
        # Store once before either call, so failure on the second
        # return tests rollback of an already executed write.
        words[11:] = [
            (0x17802, 0xF00),  # R1 = 0
            (0xE000007802, 0xF00),  # R0 = first continuation
            (0x4000007944, 0x3C00000),  # CALL to instruction 18
            (0x10000007802, 0xF00),  # R0 = second continuation
            (0x2000007944, 0x3C00000),
            (0x0502007986, 0xC101904),
            (0x794D, 0x3800000),
            (helper << 32 | 0x05057810, 0x7FFE0FF),  # R5 += immediate
            (0xFFFFFEC000007950, 0x3C3FFFF),  # RET via R0:R1
            (0xFFFFFFF000007947, 0x383FFFF),
            *[(0x7918, 0)] * 3,
        ]
        strings += b"$__internal_plus\0"
    code = b"".join(struct.pack("<QQ", *pair) for pair in words)
    sym = (
        bytes(24)
        + struct.pack("<IBBHQQ", 1, 18, 16, 11, 0, len(code))
        + struct.pack("<IBBHQQ", 0, 3, 0, 10, 0, 0)
        + bytes(96)
    )
    if helper is not None:
        sym += struct.pack("<IBBHQQ", 5, 2, 0, 11, 18 * 16, 6 * 16)
    info = bytes.fromhex(
        "043704007e000000040a08000200000060010c0003190c00"
        "04170c00000000000100080000f0110004170c00000000000000000000f02100"
        "031bff00041c080050000000"
    ) + struct.pack("<I", 16 * words.index((0x794D, 0x03800000)))
    if record:
        info = info.replace(
            bytes.fromhex("0c0003190c00"), bytes.fromhex("140003191400")
        )
        info = info.replace(bytes.fromhex("00f01100"), bytes.fromhex("00f03100"))
    if early:
        info = info[:-12] + struct.pack("<HHIII", 0x1C04, 12, 80, 160, 208)
    if required_block is not None:
        info = info[:4] + struct.pack("<I", 128) + info[8:]
        info = info.replace(bytes.fromhex("00f02100"), bytes.fromhex("00f42100"))
        info += struct.pack("<HHIII", 0x1004, 12, *required_block)
    if loop:
        info += bytes.fromhex("041e040000000000")
    names = b"\0.shstrtab\0.strtab\0.symtab\0.debug_frame\0.nv.info\0.nv.info.put\0.nv.callgraph\0.nv.rel.action\0.rel.debug_frame\0.nv.constant0.put\0.text.put\0"
    blob = bytearray(64)
    headers = bytearray(64)
    for name, (kind, flags, ref, payload) in zip(
        names.split(b"\0")[1:-1],
        [
            (3, 0, 0, names),
            (3, 0, 0, strings),
            (2, 0, 0, sym),
            (1, 0, 0, b""),
            (0x70000000, 0, 0, b""),
            (0x70000000, 64, 11, info),
            (0x70000001, 0, 0, b""),
            (0x7000000B, 0, 0, b""),
            (9, 64, 4, b""),
            (1, 66, 11, bytes(372 if record else 364)),
            (1, 6, 0x8000001, code),
        ],
        strict=True,
    ):
        if flags == 66:
            start = len(blob)
        headers.extend(
            struct.pack(
                "<IIQQQQIIQQ",
                names.index(name + b"\0"),
                kind,
                flags,
                0,
                len(blob),
                len(payload),
                0,
                ref,
                1,
                0,
            )
        )
        blob.extend(payload)
    ph = len(blob) + len(headers)
    blob[:64] = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x013\x07",
        2,
        190,
        126 if required_block is None else 128,
        0,
        ph,
        len(blob),
        0x590559,
        64,
        56,
        3,
        64,
        12,
        1,
    )
    programs = b"".join(
        struct.pack("<IIQQQQQQ", kind, 5, pos, 0, 0, size, size, 8)
        for kind, pos, size in [
            (6, ph, 168),
            (1, start, len(blob) - start),
            (1, ph, 168),
        ]
    )
    return bytes(blob + headers + programs)


FLOAT_MATH = (
    (0x200057245, 0x201400),  # I2F R5, R2
    (0x505057223, 5),  # FFMA R5, R5, R5, R5
    (0xBF80000005057421, 0),  # FADD R5, R5, -1
)
SELECT = (
    FLOAT_MATH[0],
    (0xFF0500720B, 0x03F04000),  # FSETP.GT.AND P0, PT, R5, RZ, PT
    (0xBF80000005057808, 0),  # FSEL R5, R5, -1, P0
)
SAT_EXP = (
    FLOAT_MATH[0],
    (0xBF00000005057423, 0x2005),  # FFMA.SAT R5, R5, R5, -0.5
    (0x500057308, 0x800),  # MUFU.EX2 R5, R5
)


class Binary(unittest.TestCase):
    def test_trap_in_linear_and_branch_paths(self):
        trap = (0x40000795C, 0x300000)
        for branch in ([], [(0x1000000947, 0x3800000)]):
            def module(word):
                return cubin(arithmetic=branch + [word, (0x2A00057802, 0xF00)])

            self.assertIn("trap;", sass.translate(module(trap)))
            for bad in ((trap[0] ^ 1, trap[1]), (trap[0], trap[1] ^ 1)):
                with self.assertRaises(Unsupported):
                    sass.translate(module(bad))

    def test_exponential_operations(self):
        program = sass.translate(cubin(arithmetic=SAT_EXP))
        self.assertIn("cvt.sat.f32.f32", program)
        self.assertIn("ex2.approx.ftz.f32", program)
        down = (SAT_EXP[1][0], 0x4005)
        shift = (0x1705057819, 0x6FF)
        code = sass.translate(cubin(arithmetic=(SAT_EXP[0], down, shift)))
        self.assertIn("fma.rm.f32", code)
        self.assertIn("shl.b32", code)
        for invalid in (
            (SAT_EXP[2][0], 0x801),
            (down[0], 0x6005),
            (0x2005057819, 0x6FF),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(Unsupported):
                sass.translate(cubin(arithmetic=(SAT_EXP[0], invalid)))

    def test_stride_loop(self):
        data = cubin(loop=True)
        self.assertIn("@%p2 bra stride_loop", sass.translate(data))
        for original, corrupt in (
            (0xFFFFFFB000008947, 0xFFFFFFB100008947),  # unaligned
            (0xFFFFFFB000008947, 0xFFFFFFD000008947),  # jumps past store
            (0x02027A10, 0x03027A10),  # wrong induction source
        ):
            pos = data.index(struct.pack("<Q", original))
            with self.subTest(corrupt=corrupt), self.assertRaises(Unsupported):
                sass.translate(
                    data[:pos] + struct.pack("<Q", corrupt) + data[pos + 8 :]
                )

    def test_nested_loop(self):
        data = cubin(loop=True, nested=True)
        asm = sass.translate(data)
        self.assertIn("@!%p1 bra block12;", asm)
        self.assertIn("@!%p0 bra block9;", asm)
        self.assertEqual(asm.count("trap;"), 2)
        # Invalid displacement, missing inner predicate and a back edge
        # that makes the induction register depend on an address half.
        for old, new in (
            (0xFFFFFFD000009947, 0xFFFFFFD100009947),
            (0xFFFFFFD000009947, 0xFFFFFFD00000A947),
            (0xFFFFFF6000008947, 0xFFFFFF6000008947 | (1 << 16)),
            (0x104047810, 0x104077810),
        ):
            with self.subTest(value=new), self.assertRaises(Unsupported):
                sass.translate(
                    data.replace(struct.pack("<Q", old), struct.pack("<Q", new))
                )

    def test_control_flow_types(self):
        from metalport.compiler.sass_cfg import verify, graph

        # A scalar present on only one predecessor cannot feed a join.
        with self.assertRaisesRegex(Unsupported, "inconsistent"):
            verify(
                {0: (1, 2), 1: (2,), 2: ()},
                [{}, {}, {3: "word"}],
                [{}, {3: "word"}, {}],
                {},
                {},
                {},
                {},
            )
        # A back edge invalidates a formerly valid pair, even when both
        # halves still have the correct individual register types.
        with self.assertRaisesRegex(Unsupported, "pointer halves"):
            verify(
                {0: (1,), 1: (2,), 2: (1, 3), 3: ()},
                [{}, {2: "address", 3: "high"}, {5: "high"}, {}],
                [
                    {2: "address", 3: "high", 4: "address", 5: "high"},
                    {},
                    {3: "high"},
                    {},
                ],
                {2: (3, 5)},
                {},
                {},
                {1: {2}},
            )
        sync = (0x7941, 0x3800000)
        exit_word = (0x794D, 0x3800000)
        with self.assertRaisesRegex(Unsupported, "join region"):
            graph(
                [(0x2000007945, 0x3800000), (0x1000000947, 0x3800000), sync, exit_word]
            )

    def test_split_pointer_carry(self):
        from metalport.compiler.sass_cfg import transfer

        initial = {(2, 3, None)}
        pending = transfer(initial, {2: "address", 515: "carry"}, None, (2, 515), None)
        self.assertEqual(pending, {(2, 3, 515)})
        self.assertFalse(transfer(pending, {3: "high"}, None, None, (3, 514)))
        self.assertFalse(transfer(pending, {515: "predicate"}, None, None, None))
        self.assertEqual(transfer(pending, {3: "high"}, None, None, (3, 515)), initial)

    def test_selection(self):
        ptx = sass.translate(cubin(arithmetic=SELECT))
        self.assertIn("setp.gt.f32", ptx)
        self.assertIn("selp.f32", ptx)
        with self.assertRaisesRegex(Unsupported, "selection predicate"):
            sass.translate(cubin(arithmetic=(SELECT[0], SELECT[2])))

    def test_mask_and_ordered_comparisons(self):
        mask = (
            FLOAT_MATH[0],
            (0x5A0002007A0C, 0x03F04070),  # unsigned comparison against size
            (0x3F800000FF057807, 0x04000000),  # SEL R5, RZ, 1.0 bits, !P0
        )
        ptx = sass.translate(cubin(arithmetic=mask))
        self.assertIn("setp.gt.u32", ptx)
        self.assertIn("selp.u32", ptx)
        with self.assertRaisesRegex(Unsupported, "selection predicate"):
            sass.translate(cubin(arithmetic=(mask[0], mask[2])))
        for mod, cmp in ((0x03804000, "gt"), (0x03803000, "le")):
            words = (FLOAT_MATH[0], (0xFF0505720A, mod))
            self.assertIn(f"setp.{cmp}.f32", sass.translate(cubin(arithmetic=words)))
            with self.assertRaises(Unsupported):
                sass.translate(cubin(arithmetic=(words[0], (words[1][0], mod | 1))))

    def test_arithmetic(self):
        ptx = sass.translate(cubin(arithmetic=FLOAT_MATH))
        for instr in ("cvt.rn.f32.s32", "fma.rn.f32", "add.f32"):
            self.assertIn(instr, ptx)
        for i, (low, high) in enumerate(FLOAT_MATH):
            broken = list(FLOAT_MATH)
            broken[i] = (low, high | 0x800000)
            with self.subTest(i=i), self.assertRaises(Unsupported):
                sass.translate(cubin(arithmetic=broken))

    def test_ptx_and_raw_blocks(self):
        for flag in (True, False):
            self.assertEqual(
                fatbin.unpack(envelope(image(compress=flag)), 4096), ("ptx", PTX)
            )
        self.assertEqual(fatbin._inflate(b"\x13a\x01\0\x10b", 9), b"aaaaaaaab")
        for block in (
            b"\xff",
            b"\x0f\x01\0",
            b"\x10a\0\0",
            b"\x10a\x03\0",
            b"\x50x",
            b"\x10a\x01",
        ):
            with self.assertRaises(Unsupported):
                fatbin._inflate(block, 10)

    def test_reject_bad_images(self):
        for raw in (
            envelope(),
            envelope(image(), image()),
            envelope(image())[:-1],
            envelope(image() + b"x"),
            envelope(image(PTX.replace(b"89", b"80"))),
            envelope(image(PTX + b"\0trailing")),
            envelope(image(compress=True))[:-1] + b"x",
        ):
            with self.assertRaises(Unsupported):
                fatbin.unpack(raw, 4096)
        with self.assertRaises(Unsupported):
            fatbin.unpack(envelope(image(compress=True)), 20)

    def test_linked_entry_abi(self):
        # A linked entry builds its own Arguments and calls the shared
        # signature reader without the single-entry version assignment.
        current = sass._module(cubin(required_block=(32, 1, 1)))[1]
        self.assertEqual(current.required_block, (32, 1, 1))
        args = sass.Arguments()
        args.arch = 89
        args.register_count = 8
        _, parts, _, text, *_ = sass._sections(cubin())
        symbols = list(sass._SYMBOL.iter_unpack(parts[3]))

        def signature(info):
            return sass._signature(
                args,
                info,
                parts[text],
                parts[text],
                parts[text],
                (),
                b"put",
                text - 1,
                len(parts[text - 1]),
                symbols,
                False,
            )

        with self.assertRaisesRegex(Unsupported, "target attributes"):
            signature(sass._sections(cubin(required_block=(32, 1, 1)))[1][6])
        self.assertEqual(signature(parts[6])[0], "put")
        self.assertFalse(hasattr(args, "required_block"))

    def test_records_and_exit_table(self):
        data = cubin(record=True, early=True)
        asm = sass.translate(data)
        self.assertIn(".align 4 .b8 arg1[12]", asm)
        self.assertIn("[arg1+8]", asm)
        self.assertEqual(asm.count("bra done;"), 2)
        for old, new in (
            ("005c0000", "005d0000"),  # next field would overrun the record
            ("041c0c0050000000a0000000", "041c0c005000000090000000"),
            ("00f03100", "00f04100"),
            ("ff0000000040f003", "ff0000000040f103"),
        ):
            raw = data.replace(bytes.fromhex(old), bytes.fromhex(new))
            self.assertNotEqual(raw, data)
            with self.assertRaises(Unsupported):
                sass.translate(raw)

    def test_uniform_descriptor(self):
        data = cubin()
        # The uniform load and global store must agree on their descriptor.
        changed = data.replace(
            struct.pack("<Q", 0x460000047AB9), struct.pack("<Q", 0x460000067AB9)
        )
        with self.assertRaisesRegex(Unsupported, "descriptor"):
            sass.translate(changed)
        changed = changed.replace(
            struct.pack("<Q", 0xC101904), struct.pack("<Q", 0xC101906)
        )
        self.assertEqual(sass.translate(data), sass.translate(changed))

    def test_stride_predicate(self):
        data = cubin(loop=True)
        jump = struct.pack("<Q", 0xFFFFFFB000008947)
        for pred in (1, 2):
            changed = data.replace(
                jump, struct.pack("<Q", 0xFFFFFFB000008947 | pred << 12)
            )
            with self.assertRaises(Unsupported):
                sass.translate(changed)
            # Change only the second comparison to write the new predicate.
            pos = changed.rindex(struct.pack("<Q", 0x03F06270))
            updated = (
                changed[:pos]
                + struct.pack("<Q", 0x03F06270 | pred << 17)
                + changed[pos + 8 :]
            )
            self.assertEqual(sass.translate(updated), sass.translate(data))

    def test_arithmetic_guards(self):
        mul = (0x0202057227, 0x78E00FF)
        program = sass.translate(cubin(arithmetic=[mul]))
        self.assertIn("mul.wide.u32", program)
        self.assertIn("shr.u64", program)
        for bad in ((mul[0], 0x78E0003), (0x0202051227, mul[1]), (0x0200057302, 0)):
            with self.assertRaises(Unsupported):
                sass.translate(cubin(arithmetic=[bad]))

    def test_guarded_call_region(self):
        from metalport.compiler.sass_flow import side_exits

        def block(words):
            return b"".join(struct.pack("<QQ", *pair) for pair in words)

        # BSSY, conditional branch, return PC, CALL, BSYNC, exit.
        words = [
            (0x4000007945, 0x3800000),
            (0x2000008947, 0x3800000),
            (0x4000027802, 0xF00),
            (0x2000007944, 0x3C00000),
            (0x7941, 0x3800000),
            (0x794D, 0x3800000),
        ]
        skipped, checks = side_exits(block(words), {96})
        self.assertEqual((skipped, checks), ({0, 2, 3, 4}, {1: 8}))
        with self.assertRaisesRegex(Unsupported, "call target"):
            side_exits(block(words), {112})
        for index, mask in ((0, 1 << 32), (1, 1 << 32), (2, 1 << 32), (4, 1 << 16)):
            other = words.copy()
            a, b = other[index]
            other[index] = (a ^ mask, b)
            self.assertEqual(side_exits(block(other), {96}), (set(), {}))

    def test_machine_code(self):
        self.assertIn("], 42;", sass.translate(cubin()))
        self.assertIn("], 43;", sass.translate(cubin(43)))
        data = cubin()
        for pos in [
            0,
            18,
            40,
            48,
            58,
            data.index(b"put\0", data.index(b".text.put") + 10),
            data.index(bytes.fromhex("04170c00")),
            data.index(bytes.fromhex("8679")),
            len(data) - 1,
        ]:
            with self.subTest(pos=pos), self.assertRaises(Unsupported):
                sass.translate(data[:pos] + b"\xff" + data[pos + 1 :])

    @unittest.skipUnless(
        importlib.util.find_spec("llvmlite"), "requires optional compiler"
    )
    def test_path_and_compiler(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.fatbin"
            path.write_bytes(envelope(image()))
            with self.assertRaises(Unsupported):
                cp.RawModule(path=str(path))
            with use_compiler():
                mod = cp.RawModule(path=str(path))
                self.assertIn("store", mod._kernels)
                for data in (cubin(), PTX, envelope(image(), image())):
                    path.write_bytes(data)
                    with self.assertRaises(Unsupported):
                        cp.RawModule(path=str(path))
                link = path.with_suffix(".cubin")
                link.symlink_to(path)
                path.write_bytes(cubin())
                with self.assertRaises(Unsupported):
                    cp.RawModule(path=str(link))

    @unittest.skipUnless(
        importlib.util.find_spec("llvmlite") and torch.backends.mps.is_available(),
        "requires MPS compiler",
    )
    def test_mps(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            use_compiler(),
            metalport.enable("mps") as state,
        ):
            path = Path(folder) / "test.cubin"
            path.write_bytes(cubin())
            op = cp.RawModule(path=str(path)).get_function("put")
            out = torch.full((41,), -1, dtype=torch.int32, device="mps")
            with self.assertRaises(Unsupported):
                op((2,), (32,), (cp.asarray(out[:32]), 37))
            self.assertEqual(out.cpu().tolist(), [-1] * 41)
            op((2,), (32,), (cp.asarray(out), 37))
            self.assertEqual(out.cpu().tolist(), [42] * 37 + [-1] * 4)
            self.assertEqual(state.counts["cupy/sass"], 1)
            self.assertEqual(state.counts["compiler/llvm_metal"], 1)
            path = Path(folder) / "math.cubin"
            path.write_bytes(cubin(arithmetic=FLOAT_MATH))
            op = cp.RawModule(path=str(path)).get_function("put")
            out = torch.zeros(41, dtype=torch.float32, device="mps")
            op((2,), (32,), (cp.asarray(out), 37))
            self.assertEqual(
                out.cpu().tolist(), [x * x + x - 1 for x in range(37)] + [0] * 4
            )
            path = Path(folder) / "choice.cubin"
            path.write_bytes(cubin(arithmetic=SELECT))
            op = cp.RawModule(path=str(path)).get_function("put")
            op((2,), (32,), (cp.asarray(out), 37))
            self.assertEqual(out.cpu().tolist(), [-1] + list(range(1, 37)) + [0] * 4)
            path = Path(folder) / "exp.cubin"
            path.write_bytes(cubin(arithmetic=SAT_EXP))
            op = cp.RawModule(path=str(path)).get_function("put")
            op((2,), (32,), (cp.asarray(out), 37))
            x = torch.arange(37).float()
            torch.testing.assert_close(
                out.cpu()[:37], (x.square() - 0.5).clamp(0, 1).exp2()
            )
            path = Path(folder) / "stride.cubin"
            path.write_bytes(cubin(loop=True))
            op = cp.RawModule(path=str(path)).get_function("put")
            out = torch.full((135,), -1, device="mps", dtype=torch.int32)
            with self.assertRaises(Unsupported):
                op((1,), (32,), (cp.asarray(out[:128]), 131))
            self.assertEqual(out.cpu().tolist(), [-1] * 135)
            op((1,), (32,), (cp.asarray(out), 131))
            self.assertEqual(out.cpu().tolist(), [42] * 131 + [-1] * 4)

    @unittest.skipUnless(
        importlib.util.find_spec("llvmlite") and torch.backends.mps.is_available(),
        "requires MPS compiler",
    )
    def test_nested_mps(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            use_compiler(),
            metalport.enable("mps"),
        ):
            data = cubin(loop=True, nested=True)
            for stuck in (False, True):
                path = Path(folder) / f"nested{stuck}.cubin"
                program = data
                if stuck:
                    # Keep the counter at zero. The loop budget must trap
                    # and roll back the previous store, even with valid buffers.
                    program = data.replace(
                        struct.pack("<Q", 0x104047810), struct.pack("<Q", 0x4047810)
                    )
                path.write_bytes(program)
                op = cp.RawModule(path=str(path)).get_function("put")
                out = torch.full((24,), -1, dtype=torch.int32, device="mps")
                if stuck:
                    with self.assertRaises(Unsupported):
                        op((1,), (3,), (cp.asarray(out), 19))
                    self.assertEqual(out.cpu().tolist(), [-1] * 24)
                else:
                    op((1,), (3,), (cp.asarray(out), 19))
                    self.assertEqual(out.cpu().tolist(), [3] * 19 + [-1] * 5)
