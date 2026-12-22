"""Guard the coverage required for short expert and replay experiments."""

import unittest

from validation.gguf.route_report import summarize
from validation.gguf.screen_schedules import check_replay_dispatches
from validation.gguf.tiled_report import replay_counts, reservations


def trace(graph, ids=None):
    if ids is None:
        ids = list(range(32))
    row = " ".join(map(str, ids))
    return "\n".join(f"MP_ROUTES {graph} {end} {row}" for end in range(1, 41))


class RouteTests(unittest.TestCase):
    def test_per_layer_pair_bound(self):
        data = trace(1) + "\n" + trace(6, list(range(8)) * 4)
        r = summarize(data, 10)
        self.assertEqual(r["layers_sampled"], 80)
        self.assertEqual(r["mean_distinct"], 20)
        self.assertEqual(r["pair_fraction"], 0.25)
        self.assertEqual(r["repeated_fraction"], 0.375)
        self.assertEqual(r["distinct_histogram"], {8: 40, 32: 40})
        # Three uses can share only one pair.
        r = summarize(trace(1, list(range(8)) * 3 + list(range(8, 16))), 1)
        self.assertEqual(r["mean_pairs"], 8)

    def test_missing_or_invalid_samples(self):
        valid = trace(1)
        for data in (
            valid.rsplit("\n", 1)[0],
            valid + "\n" + valid,
            trace(2),
            trace(1, [0] * 32),
            trace(1, [256] + list(range(1, 32))),
            trace(1, list(range(31))),
            trace(1, [-1] + list(range(1, 32))),
        ):
            with self.assertRaises(ValueError):
                summarize(data, 1)
        with self.assertRaises(ValueError):
            summarize(valid, 6)
        with self.assertRaises(ValueError):
            summarize(
                valid + "\n" + trace(6).replace("MP_ROUTES 6 40 ", "MP_ROUTES 6 41 "), 6
            )

    def test_replay_replacement_counts(self):
        keep = "MP_TILE_COPY 2057 8192 1 1\n"
        before = keep + "MP_TILE_COPY 2051 8192 1 1\n" * 2
        entry = "MP_REPLAY_CONV 8192 2048 8192\n"
        after = keep + entry * 2
        self.assertEqual(
            replay_counts(before, after)["replaced_copies"], {"2051x8192x1x1": 2}
        )
        for a, b in (
            (before, before),
            (before, keep + entry),
            (before, after + entry),
            (before + entry, after),
            (before, after.replace("8192\n", "1\n")),
            (before, after.replace("2048", "2049")),
            (before, after + "MP_REPLAY_CONV"),
        ):
            with self.assertRaises(ValueError):
                replay_counts(a, b)

    def test_reservation_diagnostics(self):
        log = (
            "I sched_reserve:    MTL0 compute buffer size =   455.90 MiB\n"
            "I sched_reserve:    CPU compute buffer size =    98.62 MiB\n"
            "W ~llama_context:  MTL0 compute buffer size of 481.4142 MiB, "
            "does not match expectation of 455.8997 MiB"
        )
        self.assertEqual(
            reservations(log),
            dict(
                reserved_mib=[455.90],
                shutdown=[dict(actual_mib=481.4142, expected_mib=455.8997)],
            ),
        )
        self.assertEqual(reservations("")["shutdown"], [])

    def test_synthetic_dispatch_trace(self):
        trace_log = "".join(
            f"MP_REPLAY_CONV {n}\n" * 81
            for n in ("8192 2048 8192", "1024 512 1027", "137 77 137", "64 64 64")
        )
        check_replay_dispatches("fused", trace_log)
        check_replay_dispatches("lanes", "")
        with self.assertRaises(ValueError):
            check_replay_dispatches("fused", trace_log + "MP_REPLAY_CONV 128 128 128")
        with self.assertRaises(ValueError):
            check_replay_dispatches("lanes", trace_log)
