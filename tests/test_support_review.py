"""Independent confirmation checks on saved prices and positions. OpenAI Codex assisted."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from spxv2.support_review import FOLDER, support_review


class ConfirmationSupport(TestCase):
    def test_replay_and_independent_conditional_means(self):
        report = support_review()
        self.assertEqual((report['seed'], report['replicates']), (371010, 2000))
        self.assertEqual([report[k] for k in ('decisions','outside','variance','maturity','moneyness')],
                         [900000,233146,85697,180000,92])
        self.assertEqual((report['matched'],report['excluded']), (29603,397))
        np.testing.assert_allclose([report['primary_gap'],report['hybrid_gap']],
                                   [-240.59797199,-254.01585846], rtol=0, atol=1e-5)
        with np.load(FOLDER/'hedge16.npz', allow_pickle=False) as z:
            daily = z['losses'][:,0,1]
            omitted = np.unique(z['rejected'][:,1])
        included = np.setdiff1d(np.arange(30000), omitted)
        for label, ids, interval in [
            ('matched',included,[-4.61281346,3.57834469]),
            ('full',np.arange(30000),[-1.67986322,6.49771320]),
            ('excluded',omitted,[207.68058191,238.51971779]),
        ]:
            expected = daily[2,ids].mean()-daily[0,ids].mean()
            self.assertAlmostEqual(report[label+'_mean'], expected, places=8)
            np.testing.assert_allclose(report[label+'_ci'], interval, rtol=0, atol=1e-5)
        self.assertLess(report['matched_mean'], 0)
        self.assertGreater(report['full_mean'], 0)

    def test_reject_wrong_parameter_binding(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'delta.npz'
            np.savez(path, params_sha256='foreign')
            with self.assertRaisesRegex(ValueError, 'parameters'):
                support_review(path)

    def test_reject_reordered_path_ids(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'delta.npz'
            with np.load(FOLDER/'deltas.npz', allow_pickle=False) as z:
                np.savez(path, params_sha256=z['params_sha256'], path=z['path'][::-1], seeds=z['seeds'])
            with self.assertRaises(AssertionError):
                support_review(path)

    def test_reject_unrecorded_missing_position(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'delta.npz'
            with np.load(FOLDER/'deltas.npz', allow_pickle=False) as z:
                data = dict(z)
            data['delta'][1,0,0] = np.nan
            np.savez(path, **data)
            with self.assertRaises(AssertionError):
                support_review(path)

    def test_reject_corrupted_position_via_cash_ledger(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'delta.npz'
            with np.load(FOLDER/'deltas.npz', allow_pickle=False) as z:
                data = dict(z)
            data['delta'][2,0,0] += .01
            np.savez(path, **data)
            with self.assertRaises(AssertionError):
                support_review(path)
