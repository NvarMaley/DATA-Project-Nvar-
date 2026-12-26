"""Development fixtures for first-convergence selection and stream isolation. Codex assisted."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import confirm
import paths16
import risk17
from spxv2.hedge_ledger import coupled_paths


class Confirmation(unittest.TestCase):
    def test_first_joint_fit_and_unfinished_prefix(self):
        days = ['2022-01-31', '2022-02-01', '2022-02-02', '2022-02-03']
        seen = []
        def read(day):
            seen.append(day)
            records = {'scalar':dict(status='converged',params=[1]*5),
                       'guarded':dict(status='budget' if day == days[1] else 'converged',params=[2]*5)}
            return records, {'scalar':'a', 'guarded':'b'}
        result = confirm.first_eligible(days[::-1], read, days[1])
        self.assertEqual(seen, days[1:3])
        self.assertEqual(result['date'], days[2])
        self.assertEqual(result['params'], [2]*5)
        self.assertIsNone(confirm.first_eligible(days[:2], read, days[1])['params'])
        with self.assertRaises(ValueError):
            confirm.first_eligible(days, lambda d: ({}, {}) if d==days[1] else read(d), days[1])

    def test_isolated_fixture(self):
        params = np.array([.04, 2., .04, .3, -.7])
        rule = dict(confirm.RULE, hedging_seeds=[11,12,13], outer=14, inner=15)
        h, r = confirm.kernels(params, rule)
        self.assertIsNot(h, paths16)
        self.assertIsNot(r, risk17)
        self.assertEqual(paths16.SEEDS, [271005,271006,271007])
        self.assertEqual(h.SEEDS, [11,12,13])
        np.testing.assert_array_equal(r.parameters(), params)
        _, s, v = next(coupled_paths(2500., params, .03, .015, np.random.SeedSequence([14,3]), 250))
        spot, var = r.outer(3, params)
        np.testing.assert_array_equal(spot, s[:,10])
        np.testing.assert_array_equal(var, np.maximum(v[:,10],0))
        old = risk17.nested(3, 0, spot[:1], var[:1], params)
        new = r.nested(3, 0, spot[:1], var[:1], params)
        self.assertFalse(np.array_equal(old, new))
        np.testing.assert_array_equal(r.nested(3, 0, spot[:1], var[:1], params), new)
        ledger = confirm.isolated('ledger16', {271005:11,271008:14})
        self.assertIn(11, ledger.build.__code__.co_consts)
        self.assertNotIn(271005, ledger.build.__code__.co_consts)
        self.assertTrue(callable(confirm.isolated('merge17', {}).build))

    def test_allocation_rejects_invalid_bounds(self):
        for first,stop,workers in ((-1,2,1),(2,2,1),(0,121,1),(0,1,0)):
            with self.assertRaises(ValueError):
                confirm.dispatch(None, None, first, stop, workers)
