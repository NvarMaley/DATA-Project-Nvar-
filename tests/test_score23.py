"""Synthetic and validation-only checks for the frozen score adapter. Codex assisted."""
from argparse import Namespace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import score23 as scorer
from spxv2 import market15


def matrix(n,start=0):
    i = np.arange(n)
    return np.column_stack([start+i,np.where(i%2,-1,1),2500.+0*i,2450.+10*(i%10),
                            30.+10*(i//10),.03+0*i,.015+0*i,99.+0*i,101.+0*i,100.+0*i,1.+0*i])


def stored(prices):
    p = np.array(prices)
    e = p-100
    return dict(all_count=3,supported=2,compatible_count=2,adequate=False,status='priced',
                predictions=prices,priced=2,absolute=abs(e).sum(),squared=e@e,hits=int((abs(e)<=1).sum()))


class FrozenComparison(TestCase):
    def test_reject_before_reading(self):
        with TemporaryDirectory() as directory:
            marker = Path(directory)/'release.json'
            marker.write_text('{"approved":false}')
            with self.assertRaises(PermissionError):
                scorer.run(Namespace(release=marker,sha256=scorer.digest(marker)))

    def test_validation_equivalence(self):
        fit = matrix(50)
        mid = market15.objective_prices(fit)(market15.STARTS[0])
        fit[:,7:10] = mid[:,None]+np.array([-.1,.1,0.])
        x = matrix(3,100)
        x[-1,6],x[-1,10] = np.nan,0
        rows = dict(scalar=dict(score=stored([101.,102.])),
                    guarded=dict(score=stored([99.,98.]),params=market15.STARTS[1]))
        data = dict(date='2022-01-04',source='observed',fit=fit,score=x,
                    guarded_params=market15.STARTS[1],
                    scalar=np.array([101.,102.,np.nan]),guarded=np.array([99.,98.,np.nan]))
        with patch.object(market15,'scalar_at_guarded',return_value=(np.array([91.,90.]),'priced')):
            a = market15.assess(data)
            b,receipt = scorer.evaluate(fit,x,rows,'observed')
        for key in ['own','fixed']:
            np.testing.assert_array_equal(a[key],b[key])
        self.assertEqual(receipt['fit']['selected'],a['receipt']['fit']['selected'])
        rows['scalar']['score']['predictions'] = [55.,66.]
        with self.assertRaises(AssertionError):
            scorer.align(rows['scalar']['score'],x)

    def test_windows_and_missing_days(self):
        rows = []
        for day in ['2022-01-04','2022-01-05','2022-02-01','2022-02-02','2022-02-03']:
            pred = np.array([[10.],[11.],[14.]])
            if day=='2022-02-02':
                pred[0] = np.nan
            stats = scorer.stats(pred,np.array([10.]),np.array([9.]),np.array([11.]),np.array([True]))
            rows.append(dict(date=day,panel='fixed',sample='compatible',**stats))
        summary,tests = scorer.summaries(pd.DataFrame(rows))
        self.assertEqual(set(tests.window),{'full','january','feb_dec'})
        self.assertEqual(summary.query("method=='mlp'").set_index('window').days.to_dict(),
                         {'full':4,'january':2,'feb_dec':2})
        self.assertTrue(tests[tests.window=='january'].descriptive.all())
        self.assertTrue((summary[summary.method=='mlp'].mae==4.).all())
