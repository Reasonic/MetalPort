"""Keep FastWan CLI defaults, explicit previews and resumed layouts independent."""
import contextlib
import io
import unittest
from unittest.mock import patch

try:
    from fastwan_long import parse_args, resolve_head_chunk, resolve_fusion, resolve_joined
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

    def test_joined_queries_are_bounded_and_resume_safe(self):
        small = ["--width","832","--height","480","--frames","81"]
        saved = {"settings":{"head_chunk":1}, "join_queries":True}
        self.assertFalse(resolve_joined(parse_args(small)))
        self.assertTrue(resolve_joined(parse_args(small+["--join-queries"])))
        self.assertTrue(resolve_joined(parse_args(small),saved))
        with self.assertRaises(ValueError):
            resolve_joined(parse_args(small+["--no-join-queries"]),saved)
        for flags in ([],small+["--standard-attention"],small+["--kv-stride","2"]):
            with self.assertRaises(ValueError):
                resolve_joined(parse_args(flags+["--join-queries"]))

    def test_resume_retains_layout(self):
        args = parse_args(["--resume"])
        for settings in ({},{"head_chunk":1},{"head_chunk":3}):
            self.assertEqual(resolve_head_chunk(args,{"settings":settings}),settings.get("head_chunk"))
        args = parse_args(["--resume","--head-chunk","2"])
        self.assertEqual(resolve_head_chunk(args,{"settings":{}}),2)

    def test_fusion_only_for_supported_dense_layout(self):
        with patch("metalport.mlx_rotary.available", return_value=True):
            self.assertTrue(resolve_fusion(parse_args([])))
            self.assertTrue(resolve_fusion(parse_args(["--tiny"])))
            for flags in (["--standard-attention"], ["--head-chunk", "2"], ["--kv-stride", "6"],
                          ["--no-fused-rotary"], ["--rows", "2048"]):
                self.assertFalse(resolve_fusion(parse_args(flags)))
        with patch("metalport.mlx_rotary.available", return_value=False):
            self.assertFalse(resolve_fusion(parse_args([])))
            with self.assertRaises(ValueError):
                resolve_fusion(parse_args(["--fused-rotary"]))

    def test_community_probe_requires_explicit_choice(self):
        with patch("metalport.mlx_rotary.available", side_effect=lambda *,trial: trial):
            self.assertFalse(resolve_fusion(parse_args([])))
            self.assertTrue(resolve_fusion(parse_args(["--fused-rotary"])))
            self.assertFalse(resolve_fusion(parse_args(["--no-fused-rotary"])))
            with self.assertRaises(ValueError):
                resolve_fusion(parse_args(["--fused-rotary","--rows","2048"]))

    def test_resume_retains_rotary_implementation(self):
        old = {"settings": {"head_chunk": 1}}
        new = {**old, "fused_rotary": True}
        with patch("metalport.mlx_rotary.available", return_value=True):
            self.assertFalse(resolve_fusion(parse_args(["--resume"]), old))
            self.assertTrue(resolve_fusion(parse_args(["--resume"]), new))
            with self.assertRaises(ValueError):
                resolve_fusion(parse_args(["--resume", "--no-fused-rotary"]), new)
        with patch("metalport.mlx_rotary.available", return_value=False):
            with self.assertRaises(ValueError):
                resolve_fusion(parse_args(["--resume"]), new)
