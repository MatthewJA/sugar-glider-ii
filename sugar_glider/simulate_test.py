"""Tests for simulate.py."""

import unittest

import numpy as np

from sugar_glider import simulate

class SimulateTest(unittest.TestCase):
    def test_rm_synthesis_matrix_shapes(self):
        """Shape test for rm_synthesis_matrix."""
        d = 29
        c = 31
        phis = np.linspace(0, 1, d)
        channels = np.linspace(0, 1, c)
        weights = np.ones(c)
        rmsm = simulate.rm_synthesis_matrix(phis, channels, weights)
        self.assertEqual(rmsm.shape, (c, d))


if __name__ == '__main__':
    unittest.main()
