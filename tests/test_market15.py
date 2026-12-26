"""Validation-only scoring, solver parity and isolation checks. Codex assisted."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from spxv2 import market15 as market
from spxv2.calibration import C, STARTS


def quotes(n, offset=0):
    i = np.arange(n)
    return np.column_stack((offset+i, np.where(i % 2, -1, 1), np.full(n, 2500.),
                            2450.+(i % 10)*10., 30+(i//10)*10, np.full(n, .03),
                            np.full(n, .015), np.full(n, 99.), np.full(n, 101.),
                            np.full(n, 100.), np.ones(n)))


def example():
    fit, score = quotes(50), quotes(3, 100)
    score[-1, 6] = np.nan
    score[-1, 10] = 0.
    return dict(date='2022-01-04', source='observed', fit=fit, score=score,
                scalar=np.array([101., 102., np.nan]), guarded=np.array([99., 98., np.nan]),
                guarded_params=STARTS[1])


class MarketValidation(unittest.TestCase):
    def test_guard(self):
        for day in ('2019-12-31', '2023-01-03', '20211231'):
            with self.assertRaises(PermissionError):
                market.validate(dict(example(), date=day))
        with self.assertRaises(ValueError):
            market.validate(dict(example(), source='missing'))
        data = example()
        data['score'][0, :2] = [0, -1]
        with self.assertRaises(ValueError):
            market.validate(data)
        data = example()
        data['guarded'][1] = np.nan
        with self.assertRaises(ValueError):
            market.validate(data)
        data = example()
        data['scalar'][-1] = 3.
        with self.assertRaises(ValueError):
            market.validate(data)

    def test_price_kernel(self):
        panel = quotes(50)
        prices = market.objective_prices(panel)
        for params in [*STARTS, market.BOX[:, 0], market.BOX[:, 1], STARTS[0]]:
            reference = market.model()[0](market.matrix(panel, params), panel[:, 1])[0]
            np.testing.assert_allclose(prices(params), reference, atol=1e-10, rtol=1e-12)

    def test_restarts_and_budget(self):
        panel = quotes(50)
        target = market.objective_prices(panel)(STARTS[0])
        panel[:, 7:10] = target[:, None]+np.array([-.1, .1, 0.])
        result = market.refit(panel)
        self.assertEqual(result['selected'], 0)
        self.assertAlmostEqual(result['loss'], 0., places=9)
        self.assertEqual(len(result['starts']), 3)
        for i, start in enumerate(result['starts']):
            self.assertEqual(start['start'], i)
            self.assertLessEqual(start['actual'], C['max_calls_per_start'])
            self.assertEqual(start['actual'], sum(event['actual'] for event in start['events']))
        self.assertEqual(market.refit(panel[:-1])['status'], 'insufficient')

    def test_frozen_and_refit(self):
        data = example()
        fit = dict(status='converged', params=STARTS[0], starts=[])
        with patch.object(market, 'refit', return_value=fit) as refit, patch.object(
                market, 'scalar_at_guarded', return_value=(np.array([11., 12.]), 'priced')):
            out = market.assess(data)
            self.assertIs(refit.call_args.args[0], data['fit'])
        np.testing.assert_array_equal(out['own'][0], data['scalar'])
        np.testing.assert_array_equal(out['fixed'][0], [11., 12., np.nan])
        for name, params in [('fixed', STARTS[1]), ('own', STARTS[0])]:
            np.testing.assert_array_equal(out[name][1], data['guarded'])
            self.assertTrue(np.isnan(out[name][:, 2]).all())
            x = market.matrix(data['score'][:2], params)
            np.testing.assert_allclose(out[name][2, :2], market.model()[0](x, [1, -1])[0])
            self.assertEqual(out['receipt'][name]['matched'], 2)

    def test_missing_archive(self):
        data = dict(example(), source='missing', fit=quotes(0), score=quotes(0),
                    scalar=np.empty(0), guarded=np.empty(0), guarded_params=np.full(5, np.nan))
        with TemporaryDirectory() as folder:
            src = Path(folder)/'2022-01-04.npz'
            dst = Path(folder)/'out'
            dst.mkdir()
            np.savez(src, **data)
            self.assertEqual(market.run(src, dst), ('2022-01-04', 'missing', 0, 0))
            with np.load(dst/src.name, allow_pickle=False) as z:
                self.assertEqual(z['fixed'].shape, (3, 0))
                self.assertEqual(json.loads(str(z['receipt']))['input_sha256'], market.digest(src))
