"""Numerical integration across the development-only interface. Codex assisted."""
import unittest
import numpy as np
from spxv2.heston_cases import BASE, TOL_P, TOL_D
from spxv2.heston_scalar import ScalarCompiler
from spxv2.synthetic_labels import development_chunk
from spxv2.mlp_design import paired_rows, check_development, normalised_target


class Labels(unittest.TestCase):
    def test_reserved_and_invalid_ranges(self):
        for name, start, stop in [('test', 0, 1), ('stress', 0, 1),
                                  ('train', -1, 2), ('validation', 0, 9601)]:
            with self.assertRaises(ValueError):
                development_chunk(name, start, stop, None)

    def test_two_complete_surfaces(self):
        BASE.mkdir(parents=True, exist_ok=True)
        compiler = ScalarCompiler()
        blocks = []
        for split in ('train', 'validation'):
            part, audit = development_chunk(split, 0, 16, compiler)
            self.assertTrue(part['valid'].all(), audit.reason.tolist())
            self.assertEqual(part['valid'].shape, (16, 2))
            self.assertLessEqual(abs(audit.price_parity).max(), TOL_P)
            self.assertLessEqual(abs(audit.delta_parity).max(), TOL_D)
            rows = paired_rows(part['X'], part['group'], part['pair'], split)
            y = normalised_target(rows['X'], rows['side'], part['price'].ravel())
            np.testing.assert_allclose(y.reshape(-1, 2)*2500, part['price'])
            blocks.append(rows)
        check_development(*blocks)
