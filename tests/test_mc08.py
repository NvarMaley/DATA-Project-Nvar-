"""Deterministic Monte Carlo stream and pairing controls. Codex assisted."""
from dataclasses import replace
import unittest
import numpy as np
from spxv2.heston_cases import fixtures
from spxv2.mc import generator, evolve, simulate, contributions, fit, estimate


class MonteCarloControls(unittest.TestCase):
    def setUp(self):
        self.o = fixtures()[6]

    def test_disjoint_streams_and_replay(self):
        first = generator('production', 0, 0).standard_normal(16)
        np.testing.assert_array_equal(first, generator('production', 0, 0).standard_normal(16))
        for key in [('pilot', 0, 0), ('production', 1, 0), ('production', 0, 1)]:
            self.assertFalse(np.array_equal(first, generator(*key).standard_normal(16)))

    def test_adjacent_pairs_and_coupled_shocks(self):
        z = generator('production', 0, 0).standard_normal((256, 2, 12))
        for n, plain, anti, v, count in simulate(self.o, 'production', 0, 0, 6, [32, 256]):
            z_n = z.reshape(n, 256//n, 2, 12).sum(axis=1)/np.sqrt(256//n)
            raw, var, neg = evolve(self.o, z_n)
            minus = evolve(self.o, -z_n[:, :, :6])[0]
            np.testing.assert_array_equal(v, var)
            self.assertEqual(count, neg)
            np.testing.assert_array_equal(plain[::2], anti[::2])
            np.testing.assert_array_equal(plain[1::2], raw[6:])
            np.testing.assert_array_equal(anti[1::2], minus)

    def test_deterministic_control_and_parity(self):
        o = replace(self.o, v0=0., theta=0., xi=0.)
        growth, v, negatives = evolve(o, np.ones((32, 2, 10)))
        np.testing.assert_array_equal(v, 0.)
        self.assertEqual(negatives, 0)
        x = contributions(o, growth)
        np.testing.assert_array_equal(fit(x), 0.)
        np.testing.assert_array_equal(estimate(x, fit(x)), x[:, :4])
        np.testing.assert_allclose(x[:,0]-x[:,1], o.spot*np.exp(-o.q*o.t)-o.strike*np.exp(-o.r*o.t))
        np.testing.assert_allclose(x[:,2]-x[:,3], np.exp(-o.q*o.t))
