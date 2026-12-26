"""Exercise allocation and mode boundaries. OpenAI Codex assisted."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from spxv2.synthetic_design import design
from spxv2.mlp_schedule import schedule


class Schedule(unittest.TestCase):
    def setUp(self):
        self.parts = []
        for name, frame in design(smoke=True).items():
            if name in ('train', 'validation'):
                shape = (len(frame['pair']), 2)
                frame.update(split=name, valid=np.ones(shape, dtype=bool), price=np.ones(shape))
                self.parts.append(frame)

    def test_mode_guard(self):
        with TemporaryDirectory() as root:
            for mode in (False, 'yes'):
                with self.assertRaises(ValueError):
                    schedule(*self.parts, Path(root)/'models', rehearsal=mode)
            self.assertFalse((Path(root)/'models').exists())

    def test_no_silent_switch(self):
        def wrong_mode(a,b,trial,**kwargs):
            return dict(trial=trial, rehearsal=False)
        with TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError,'mode'):
                schedule(*self.parts, Path(root)/'models', rehearsal=True, fit=wrong_mode)

    def test_failed_screen(self):
        calls = []
        def failed(a,b,trial,**kwargs):
            calls.append(trial.id)
            raise ArithmeticError('Nonfinite loss')
        with TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError,'failed'):
                schedule(*self.parts, Path(root)/'models', rehearsal=True, fit=failed)
            self.assertEqual(calls, list(range(1,9))+[14,15])

    def test_quarter_curve_needs_two_surfaces(self):
        from spxv2.mlp_fit import prepare
        from spxv2.mlp_design import fit_scaler
        train, val = self.parts
        subset = {k:v[:64] if isinstance(v,np.ndarray) else v for k,v in train.items()}
        quarter = prepare(subset,val,.25)[0]
        with self.assertRaisesRegex(ValueError,'zero variance'):
            fit_scaler(quarter['X'],quarter['side'])
        full = prepare(train,val,.25)[0]
        self.assertEqual(len(np.unique(full['group'])),2)
        self.assertTrue((fit_scaler(full['X'],full['side']).scale>0).all())

    def test_parallel_matches_serial(self):
        with TemporaryDirectory() as root:
            ledgers = []
            for workers in (1, 2):
                directory = Path(root)/str(workers)
                rows, winner = schedule(*self.parts, directory, rehearsal=True,
                                        workers=workers, fit=fixture_trial)
                self.assertIsNone(winner)
                self.assertEqual(len(list(directory.glob('*.npz'))), 19)
                self.assertTrue(all(r['status']=='ok' for r in rows))
                ledgers.append([{k:v for k,v in row.items() if k!='seconds'} for row in rows])
            self.assertEqual(*ledgers)

    def test_worker_limits(self):
        with TemporaryDirectory() as root:
            for workers in (True, 0, 11, 2.5):
                with self.assertRaisesRegex(ValueError, 'workers'):
                    schedule(*self.parts, Path(root)/'models', rehearsal=True, workers=workers)

    def test_parallel_screen_failure(self):
        with TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, 'failed'):
                schedule(*self.parts, Path(root)/'models', rehearsal=True, workers=2,
                         fit=failed_trial)


def failed_trial(train, validation, trial, *, rehearsal):
    raise ArithmeticError('Synthetic screening failure')


def fixture_trial(train, validation, trial, *, rehearsal):
    from spxv2.mlp_design import fit_scaler, network
    from spxv2.mlp_fit import prepare
    data, val = prepare(train, validation, trial.fraction)
    scaler = fit_scaler(data['X'], data['side'])
    dims = [10] + [trial.width]*trial.depth + [1]
    layers = [(np.zeros((a,b)), np.zeros(b)) for a,b in zip(dims, dims[1:])]
    price, _ = network(val['X'], val['side'], scaler, layers,
                       trial.activation, trial.kind=='residual')
    return dict(trial=trial, rehearsal=rehearsal, scaler=scaler, layers=layers,
                history=np.zeros((1,2)), best_epoch=1,
                price_mae=float(np.mean(abs(price-val['price']))))
