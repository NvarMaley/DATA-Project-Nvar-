"""Reproducibility and corruption checks for the full paired design. OpenAI Codex assisted."""
import unittest
import numpy as np
from spxv2.synthetic_design import design, verify_design, verify_ranges, input_hash


class DesignTests(unittest.TestCase):
    def test_full_regeneration(self):
        original = design()
        regenerated = design()
        for name, sides in zip(original, (89600, 19200, 19200, 2048), strict=True):
            self.assertEqual(len(original[name]['pair']) * 2, sides)
            reversed_rows = {k: v[::-1] for k, v in regenerated[name].items()}
            self.assertEqual(input_hash(original[name]), input_hash(reversed_rows))

    def test_surface_leak(self):
        parts = design()
        parts['validation']['X'][:16, 5:] = parts['train']['X'][0, 5:]
        with self.assertRaisesRegex(ValueError, 'Reused'):
            verify_design(parts)

    def test_coordinates(self):
        for split, column in [('train', 3), ('stress', 2), ('stress', 8)]:
            parts = design(smoke=True)
            parts[split]['X'][0, column] = np.inf
            with self.assertRaises(ValueError):
                verify_ranges(parts)
