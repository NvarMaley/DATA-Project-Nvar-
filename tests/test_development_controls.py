"""Grouped validation fixtures. OpenAI Codex assisted."""
from unittest import TestCase
import numpy as np
from spxv2.synthetic_design import design
from spxv2.development_controls import controls
from spxv2.mlp_design import paired_rows, anchor, linear_benchmark


class Controls(TestCase):
    def setUp(self):
        parts = design(smoke=True)
        self.frames = []
        for key in ('train', 'validation'):
            f = parts[key]
            r = paired_rows(f['X'], f['group'], f['pair'], key)
            p, d = anchor(r['X'], r['side'])
            f.update(split=key, price=p.reshape(-1,2), delta=d.reshape(-1,2),
                     valid=np.ones((len(p)//2, 2), bool))
            self.frames.append(f)

    def test_pair_and_prices(self):
        train, validation = self.frames
        validation['valid'][0,1] = False
        validation['price'][0,:] = np.nan
        _, coverage, metrics = controls(train, validation)
        self.assertEqual(coverage['validation']['excluded'], 2)
        self.assertEqual(metrics[-1]['price_mae'], 0.)
        self.assertEqual(metrics[-1]['delta_rmse'], 0.)
        self.assertEqual(metrics[2]['n'], 126)

    def test_validation_cannot_fit(self):
        train, validation = self.frames
        before = controls(train, validation)[2][2]
        rows = [paired_rows(f['X'], f['group'], f['pair'], f['split']) for f in self.frames]
        model = linear_benchmark(rows[0]['X'], rows[0]['side'], train['price'].ravel())
        fixed = model(rows[1]['X'], rows[1]['side'])[0]
        validation['price'] += 3.
        after = controls(train, validation)[2][2]
        self.assertAlmostEqual(after['price_rmse']**2-before['price_rmse']**2,
            9+6*(validation['price'].mean()-3-fixed.mean()), places=7)
        self.assertEqual(before['delta_mae'], after['delta_mae'])

    def test_invalid_group_still_audited(self):
        train, validation = self.frames
        validation['valid'][:16] = False
        validation['group'][:16] = train['group'][0]
        with self.assertRaises(ValueError):
            controls(train, validation)
