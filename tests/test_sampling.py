import unittest
import numpy as np
from metalport.sampling import stratified_indices


class SamplingTests(unittest.TestCase):
    def test_identity_and_reproducibility(self):
        np.testing.assert_array_equal(stratified_indices(97,1,33), np.arange(97))
        a = stratified_indices(147600,6,1)
        self.assertEqual(len(a),24600)
        np.testing.assert_array_equal(a,stratified_indices(147600,6,7))

    def test_irregular_lengths_and_coverage(self):
        for length, stride in [(1,1),(11,5),(123,8),(35,35),(147600,6)]:
            samples = []
            for layer in range(stride):
                a = stratified_indices(length,stride,layer)
                np.testing.assert_array_equal(a//stride,np.arange((length+stride-1)//stride))
                self.assertTrue(np.all(a<length))
                samples.append(a)
            np.testing.assert_array_equal(np.unique(samples),np.arange(length))

    def test_invalid_args(self):
        for args in ((5,0,0),(5,6,0),(0,1,0),(8,3,-1)):
            with self.assertRaises(ValueError):
                stratified_indices(*args)
