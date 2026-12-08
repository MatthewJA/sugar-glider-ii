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

    def test_polarised_source_models_sample(self):
        """Shape test for sampling polarised source models."""
        model = simulate.PolarisedSourceModel(
            depth_range=simulate.FloatRange(-100, 100),
            amplitude_range=simulate.ComplexRange(0, 100),
            noise_range=simulate.NonNegativeFloatRange(0, 1),
            screens=2,
        )
        sample = model.sample(7, np.random.RandomState(seed=0))
        self.assertEqual(sample.peak_depths.shape, (7, 2))
        self.assertEqual(sample.amplitudes.shape, (7, 2))
        self.assertEqual(sample.noise.shape, (7,))

    def test_simulate_spectrum_multi_shapes(self):
        """Shape test for simulate_spectra over multiple sources."""
        n = 23
        c = 91
        screens = 2
        rng = np.random.RandomState(0)
        channels = np.linspace(0, np.pi * 2, c)
        model = simulate.PolarisedSourceModel(
            depth_range=simulate.FloatRange(-100, 100),
            amplitude_range=simulate.ComplexRange(0, 100),
            noise_range=simulate.NonNegativeFloatRange(0, 1),
            screens=screens,
        )
        sources = model.sample(n, rng)
        spectrum = simulate.simulate_spectra(sources, channels, rng)
        self.assertEqual(spectrum.shape, (n, c))

    def test_rm_synthesis_recovers_peaks(self):
        """Tests RM synthesis gets Faraday depths back."""
        c = 1000
        d = 1001
        # Large channel space = small RMSF peaks = easier peak-finding.
        channels = np.linspace(0, 500, c)
        depths = np.array([[0.5, 0.75]])
        amps = np.array([[1, 0.75]]) * 1j
        noise = np.array([0.0])
        phispace = np.linspace(-1, 1, d)
        rmsm = simulate.rm_synthesis_matrix(phispace, channels, np.ones_like(channels))
        source = simulate.PolarisedSources(
            peak_depths=depths,
            amplitudes=amps,
            noise=noise,
        )
        rng = np.random.RandomState(0)
        spectrum = simulate.simulate_spectra(source, channels, rng)[0]
        fdf = spectrum @ rmsm
        recovered_phis = phispace[np.argsort(abs(fdf))[-2:]]
        self.assertAlmostEqual(recovered_phis[0], depths[0, 1])
        self.assertAlmostEqual(recovered_phis[1], depths[0, 0])
        recovered_amps = np.sort(abs(fdf))[-2:]
        self.assertAlmostEqual(recovered_amps[0], abs(amps[0, 1]), places=1)
        self.assertAlmostEqual(recovered_amps[1], abs(amps[0, 0]), places=1)


if __name__ == "__main__":
    unittest.main()
