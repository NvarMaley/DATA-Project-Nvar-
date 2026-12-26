"""Cross-check bootstrap Expected Shortfall against the ledger. Codex assisted."""
import unittest
import numpy as np

from spxv2.hedge_ledger import tail
from spxv2.hedge_review import upper_mean


class TailReview(unittest.TestCase):
    def test_fractional_tail_on_matched_sample_size(self):
        rng = np.random.default_rng(271010)
        losses = rng.standard_normal(29997)
        for level in (.95, .975, .99):
            with self.subTest(level=level):
                reference = tail(losses, level)
                self.assertFalse(reference['mass'].is_integer())
                self.assertAlmostEqual(upper_mean(losses, level), reference['es'], places=12)

    def test_boundary_ties_and_subunit_mass(self):
        losses = np.array([2., 1., 4., 2.])
        for level, expected in ((.625, 5 / 1.5), (.95, 4.)):
            with self.subTest(level=level):
                self.assertAlmostEqual(upper_mean(losses, level), expected)
                self.assertAlmostEqual(upper_mean(losses, level), tail(losses, level)['es'])
