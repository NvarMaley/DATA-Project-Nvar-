"""Independent checks of the timing rehearsal. OpenAI Codex assisted."""
from importlib.util import module_from_spec, spec_from_file_location
from itertools import permutations
from pathlib import Path
import unittest
import numpy as np

spec = spec_from_file_location('time14', Path(__file__).resolve().parents[1]/'scripts/time14.py')
timing = module_from_spec(spec)
spec.loader.exec_module(timing)


class ValidationTiming(unittest.TestCase):
    def test_workloads(self):
        digest, panels, side = timing.workload()
        self.assertEqual(len(digest), 64)
        self.assertEqual(len(side), 4096)
        h, c = panels['heterogeneous'], panels['homogeneous']
        self.assertEqual(np.unique(h[:, 2:], axis=0).shape[0], 4096)
        self.assertEqual(np.unique(c[:, 2:], axis=0).shape[0], 1)
        np.testing.assert_array_equal(c[:, :2], h[:, :2])
        for size in timing.SIZES:
            self.assertLessEqual(abs(side[:size].sum()), 1)

    def test_rotation(self):
        self.assertEqual(set(timing.order(i) for i in range(6)), set(permutations(timing.METHODS)))
        for slot in range(3):
            counts = [sum(timing.order(i)[slot] == method for i in range(20))
                      for method in timing.METHODS]
            self.assertEqual(sorted(counts), [6, 7, 7])

    def test_pairing(self):
        rows = [dict(method=m, rotation=i, cpu_ns=(i+1)*k, output_sha256=m,
                     failures=0, nonfinite=0)
                for i in range(20) for m, k in zip(timing.METHODS, (11, 7, 1))]
        out = timing.compare(rows[::-1], 20)
        self.assertTrue(out['complete_coverage'])
        self.assertEqual(out['cpu_ratios']['guarded_over_mlp']['ci95'], [7., 7.])
        rows[1]['failures'] = 1
        self.assertFalse(timing.compare(rows, 20)['complete_coverage'])
        with self.assertRaises(ValueError):
            timing.compare(rows[:-1]+rows[:1], 20)
        rows[0]['output_sha256'] = 'different'
        with self.assertRaises(ValueError):
            timing.compare(rows, 20)

    def test_forward(self):
        _, panels, side = timing.workload()
        network = timing.model()
        for panel in panels.values():
            x, cp = panel[:64], side[:64]
            p, _, _ = timing.evaluate('mlp', 'price', x, cp, None, network)
            joint, _, _ = timing.evaluate('mlp', 'price_delta', x, cp, None, network)
            np.testing.assert_allclose(p[:, 0], joint[:, 0], rtol=1e-12, atol=1e-10)
