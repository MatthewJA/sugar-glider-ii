"""Tests for sugar_glider.train."""

import unittest

import numpy as np

from sugar_glider import train


class TestTemplateFDFs(unittest.TestCase):

    def test_shape(self):
        phis = np.linspace(-7, 7, 15, endpoint=True)
        channels = np.linspace(0.1, 1, 11)
        weights = np.ones(channels.shape, dtype=float)
        template = train.template_fdfs(phis, channels, weights)
        self.assertEqual(template.shape, (15, 15))
