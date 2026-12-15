"""Keep FastWan CLI defaults, explicit previews and resumed layouts independent."""
import contextlib
import io
import unittest

try:
    from fastwan_long import parse_args, resolve_head_chunk
except ModuleNotFoundError as exc:
    if exc.name not in {"mlx","safetensors","transformers","diffusers","imageio_ffmpeg"}:
        raise
    parse_args = None


@unittest.skipIf(parse_args is None, "Requires the FastWan environment")
class FastWanDefaults(unittest.TestCase):
    def test_full_attention_with_either_decoder(self):
        for flags in ([], ["--tiny"]):
            args = parse_args(flags)
            self.assertEqual(args.kv_stride, 1)
            self.assertEqual(args.rows, 8192)
            self.assertEqual(resolve_head_chunk(args), 1)
            self.assertEqual(args.tiny, bool(flags))

    def test_explicit_modes(self):
        self.assertIsNone(resolve_head_chunk(parse_args(["--kv-stride","6"])))
        self.assertIsNone(resolve_head_chunk(parse_args(["--standard-attention"])))
        self.assertEqual(resolve_head_chunk(parse_args(["--head-chunk","2"])), 2)
        for flags in (["--head-chunk","1","--kv-stride","6"],
                      ["--standard-attention","--kv-stride","6"],
                      ["--standard-attention","--head-chunk","1"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse_args(flags)

    def test_resume_retains_layout(self):
        args = parse_args(["--resume"])
        for settings in ({},{"head_chunk":1},{"head_chunk":3}):
            self.assertEqual(resolve_head_chunk(args,{"settings":settings}),settings.get("head_chunk"))
        args = parse_args(["--resume","--head-chunk","2"])
        self.assertEqual(resolve_head_chunk(args,{"settings":{}}),2)
