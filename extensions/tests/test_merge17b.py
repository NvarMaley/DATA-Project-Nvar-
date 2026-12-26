"""Synthetic checks of the 17b summary contract. No market or release inputs."""
from pathlib import Path
import sys
import contextlib
import io
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import merge17b as m
from spxv2.hedge_ledger import tail


class Aggregate17b(unittest.TestCase):
    def test_fractional_ties_and_repeated_indices(self):
        rng = np.random.default_rng(15)
        for n in (1, 3, 19, 20, 21, 99, 100, 101, 997):
            x = rng.integers(-10, 5, size=n).astype(float)
            sample = np.vstack([rng.integers(n, size=n), np.full(n, np.argmin(x))])
            counts = np.array([np.bincount(row, minlength=n) for row in sample])
            values = [[tail(r, level)['es'] for level in (.95, .99)] for r in x[sample]]
            np.testing.assert_allclose(m.tails_by_count(x, np.argsort(-x), counts), values, atol=1e-11)
            np.testing.assert_allclose(m.estimates(x[sample], np.zeros_like(sample))[:, :2], values, atol=1e-11)

    def test_exact_paired_redraw(self):
        x = np.random.default_rng(93).normal(size=(5, 303))
        fees = np.abs(x)/2
        x[0, :3] = np.nan
        x[1, 210:220] = np.nan
        x[3, 105:121] = np.nan
        x[4, 40:48] = np.nan
        draws = m.bootstrap(x, fees, 6, 'ok', reps=8, minimum=1)
        offset = 0
        for ids, pairs in m.SAMPLES.values():
            mask = np.isfinite(x[list(ids)]).all(0)
            groups = [np.flatnonzero(mask & (np.arange(303)//101==i)) for i in range(3)]
            rng = np.random.default_rng([571072, 6])
            for r in range(8):
                ix = np.concatenate([rng.choice(g, len(g)) for g in groups])
                for k, (a, b) in enumerate(pairs):
                    def summary(i):
                        y = x[i, ix]
                        return np.array([tail(y,.95)['es'], tail(y,.99)['es'], y.mean(), fees[i, ix].mean()])
                    np.testing.assert_allclose(draws[r, offset+k], summary(a)-summary(b), atol=1e-11)
            offset += len(pairs)

    def test_never_infer_after_failure_or_inadequate_support(self):
        y = np.ones((5, 30000))
        y[1, :1000] = np.nan
        self.assertEqual(m.stream_sizes(m.masks(y)['primary']), (9000, 10000, 10000))
        self.assertTrue(np.isfinite(m.bootstrap(y, y, 2, 'ok', reps=1)).all())
        y[1, 1000] = np.nan
        b = m.bootstrap(y, y, 2, 'ok', reps=1)
        self.assertTrue(np.isnan(b[:, 0]).all())
        self.assertTrue(np.isfinite(b[:, 1]).all())
        self.assertTrue(np.isnan(m.bootstrap(y, y, 2, 'simulation_failure', reps=1)).all())
        y[:] = np.nan
        _, rows = m.detail(dict(date='2011-10-01', group=0, size=12), 0, y, y,
                           'invalid_premium', np.full((m.DRAWS, m.N_PAIRS, 4),np.nan))
        self.assertTrue(all(r['matched']==0 and np.isnan(r['gap']) for r in rows))

    def test_dates_first_and_suppression(self):
        draws = np.empty((10, 4, m.N_PAIRS, 4))
        rows = []
        for i in range(10):
            for pair, ref in enumerate(('guarded','projection1')):
                y = (-1 if pair else 1)*float(i)
                rows.append(dict(index=i, date=f'{2010+i//2}-0{i%2+1}-01', group=0, size=i+1,
                                 sample='four', pair=pair, first='mlp', reference=ref, metric='ES95',
                                 gap=y, matched=1000+i, thin=False, infer=True, status='ok'))
                # Opposing errors cancel only when the same draw indices are combined.
                draws[i, :, pair, 0] = y + (-1)**i*np.arange(4)
        frame = pd.DataFrame(rows)
        groups, omitted, reversal = m.summarise(frame, draws)
        row = groups.iloc[0]
        self.assertEqual((row.negative, row.positive, row.ties), (0, 9, 1))
        self.assertEqual((row['mean'], row.low, row.high), (4.5, 4.5, 4.5))
        self.assertAlmostEqual(row.size_weighted, 6.)
        self.assertEqual(reversal.reversal.sum(), 9)
        self.assertTrue(omitted[omitted.unit=='year'].dates.eq(8).all())
        frame.loc[0, ['thin','infer']] = [True,False]
        row = m.summarise(frame, draws)[0].iloc[0]
        self.assertEqual(row['mean'], 4.5)
        self.assertTrue(np.isnan(row.low))
        frame.loc[0, 'status'] = 'simulation_failure'
        row = m.summarise(frame, draws)[0].iloc[0]
        self.assertEqual(row.dates, 9)
        self.assertTrue(np.isnan(row['mean']) and np.isnan(row.size_weighted))

    def test_date_failure_never_replaced(self):
        block = pd.DataFrame(dict(status=['ok']*120, premium=[33.]*120))
        self.assertEqual(m.date_status(block), 'ok')
        block.loc[42,'status'] = 'simulation_failure'
        self.assertEqual(m.date_status(block), 'simulation_failure')
        block.loc[42,'status'] = 'invalid_premium'
        with self.assertRaises(ValueError):
            m.date_status(block)


    def test_compact_roundtrip_and_tamper(self):
        # No real evidence. Use distinct dates, synthetic valid losses and mock receipts.
        entries, rows = [], []
        for i in range(30):
            day = f'{2010+i//3}-0{1+i%3}-02'
            seeds = [571100+3*i+j for j in range(3)]
            entries.append(dict(date=day, prior=f'{2009+i//3}-12-31', vix=(12,25,34)[i%3],
                                params=[1.,2.,3.,4.,5.], seeds=seeds, group=i%3, size=10, stratum=i//3))
            for b in range(120):
                k = 120*i+b
                row = dict(job=k, date=day, group=i%3, stream=b//40, seed=seeds[b//40],
                           sha256=f'{k:064x}', seconds=.1, status='ok', premium=43., decisions=7500,
                           bump_max=0., cash_error=1e-9, outside=250, zero=0, fallback=0, paired_bumps=7500)
                for name in m.POLICIES:
                    row[name+'_available'] = 250
                    row[name+'_retried'] = row[name+'_rejected'] = 0
                rows.append(row)
        gate = dict(dates=entries, lag_audit=[0,0,0], order=['v0','kappa','theta','xi','rho'],
                    coverage=[dict(year=2009,group=i,scalar='converged',guarded='converged',
                                   eligible=True,count=100) for i in range(3)] +
                             [dict(year=2009,group=-1,scalar='missing',guarded='missing',
                                   eligible=False,count=2972)])
        records = [(np.ones((5, 30000)), np.zeros((5, 30000)),
                    np.zeros((m.DRAWS,m.N_PAIRS,4)))]*30
        blocks = pd.DataFrame(rows)
        tables = m.reconcile(gate,blocks,records)
        with tempfile.TemporaryDirectory() as tmp, patch('select17b.verify', return_value=gate):
            f = Path(tmp)
            (f/'gate.json').write_bytes(m.encode(gate))
            m.release(f, m.digest(f/'gate.json'), blocks, records, tables)
            check = m.review(f)[2]
            self.assertTrue(check['groups'].ties.eq(10).all())
            self.assertTrue(check['groups'].low.eq(0).all())
            # The public tree need not contain the private notebook builder.
            if (Path(m.__file__).parent/'build17b.py').exists():
                import build17b
                scope = {}
                with patch.object(m,'review',return_value=(gate,blocks,check)), patch.object(m,'OUT',f), \
                     patch('IPython.display.display'), contextlib.redirect_stdout(io.StringIO()):
                    for kind, text in build17b.CELLS:
                        if kind=='c':
                            exec(text.replace('__COMPLETE__',m.digest(f/'result'/'complete.json')),scope)
            (f/'result'/'date_05.npz').write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'Evidence mismatch'):
                m.review(f)


if __name__=='__main__':
    unittest.main()
