"""CPU-only unit and evidence checks. No access to sensors or model weights."""
import math
import unittest
from pathlib import Path
from meter import summarize
from score import aggregate, check_trace, read, sha


class EnergyTests(unittest.TestCase):
    def test_one_wh(self):
        row = summarize([(0, 40), (3, 40), (90, 40)], 1800)
        self.assertEqual(row['watts'], 40.)
        self.assertEqual(row['joules'], 3600.)
        self.assertEqual(row['items_per_s'], 20.)
        self.assertEqual(row['joules_per_item'], 2.)
        self.assertEqual(row['items_per_wh'], 1800.)

    def test_irregular_intervals(self):
        # 1 s at mean 15 W and 3 s at mean 30 W.
        row = summarize([(0,10), (1,20), (4,40)], 7)
        self.assertEqual(row['joules'], 105.)
        self.assertEqual(row['watts'], 26.25)
        self.assertEqual(row['items_per_wh'], 240.)

    def test_pool_by_work_and_energy(self):
        one = summarize([(0, 10), (2, 10)], 2)
        two = summarize([(0, 20), (3, 20)], 3)
        row = aggregate([one,two])
        self.assertEqual(row['joules_per_item'], 16.)
        self.assertEqual(row['watts'], 16.)
        self.assertEqual(row['items_per_wh'], 225.)
        self.assertEqual(row['range_items_per_wh'], [180., 360.])

    def test_bad_readings(self):
        for points in [[], [(0, 3)], [(1, 4),(2, 2)], [(0, 4),(0, 5)],
                       [(0, 4),(1, math.nan)], [(0, 2),(1, -5)]]:
            with self.assertRaises(ValueError):
                summarize(points, 1)
        with self.assertRaises(ValueError):
            summarize([(0, 2),(2, 3)], 0)

    def test_stale_or_missing(self):
        for points in [[(i/10, 2) for i in range(101)], [(i, i+1) for i in range(11)]]:
            with self.assertRaises(ValueError):
                check_trace(dict(seconds_watts=points, **summarize(points, 10)))

    def test_saved_traces(self):
        root=Path(__file__).resolve().parents[2]/'evidence/energy'
        report=read(root/'results.json')
        self.assertEqual(sha(root/'samples.json'),report['samples_sha256'])
        traces=read(root/'samples.json')
        self.assertEqual(set(traces),set(report['trials']))
        self.assertEqual(len(traces),22)
        groups={}
        for key,trace in traces.items():
            trial=report['trials'][key]
            verified=check_trace(dict(seconds_watts=trace,**trial))
            for metric,value in verified.items():
                self.assertEqual(value,trial[metric])
            parts=key.split('-')
            name='reds' if parts[0]=='reds' else parts[0]+'-'+parts[-1]
            groups.setdefault(name,[]).append(verified)
        self.assertEqual({k:aggregate(v) for k,v in groups.items()},report['summary'])
