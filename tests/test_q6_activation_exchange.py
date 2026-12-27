"""Check every exchanged feature, including padded inputs and the second quartet."""

import unittest

from validation.gguf.build_q6_activation_exchange import exchange, patch_sources


class ActivationExchange(unittest.TestCase):
    def test_reconstruct_input(self):
        for pitch in (256, 259, 1024):
            for start in (0, 4):
                unique = set()
                for lane in range(32):
                    peer = lane ^ 16
                    def offsets(t, l, g):
                        tid = t % 16
                        x = 128*(tid//8) + 4*(tid%8) + l + 32*g
                        return tuple(x + (start + 2*(t//16) + i)*pitch for i in range(2))
                    for g in range(4):
                        for l in range(4):
                            a,b = offsets(lane,l,g),offsets(peer,l,g)
                            unique.update(a)
                            merged = a+b if lane < 16 else b+a
                            feature = 128*((lane%16)//8) + 4*(lane%8) + l + 32*g
                            self.assertEqual(merged, tuple(feature+(start+i)*pitch for i in range(4)))
                self.assertEqual(len(unique), 4*256)

    def test_unknown_layout(self):
        with self.assertRaises(ValueError):
            exchange("void kernel_mul_mv_q6_K_f32_tokens_halves_impl() {\n}")
        with self.assertRaises(ValueError):
            patch_sources({}, "unknown")
