"""Preflight tests use invented responses and no real calibration. OpenAI Codex assisted."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import search13 as s


DAY='2020-01-02'


def fake(x):
    return (x-s.LOW)/(s.HIGH-s.LOW)-np.arange(1,6)/7,0


class SearchChecks(unittest.TestCase):
    def test_invalid_point_and_cache(self):
        def fail(x):
            raise ArithmeticError('mock')
        j=s.Journal(fail,s.perf_counter())
        for _ in range(2):
            with self.assertRaises(ArithmeticError):
                j.request(np.zeros(5),2,dict(mode='demo'))
        self.assertEqual((len(j.rows),len(j.requests)),(1,1))
        self.assertIsNone(j.rows[0]['best'])
        with self.assertRaises(RuntimeError):
            j.request(np.full(5,1.01),2,dict(mode='demo'))

    def test_policies_and_budget(self):
        for arm in s.ARMS:
            with self.subTest(arm=arm):
                h=s.search(DAY,arm,fake)
                rows=h['rows']
                self.assertEqual(len(rows),100)
                self.assertEqual(len({tuple(v['x']) for v in rows}),100)
                self.assertEqual(sum(v['fail'] is not None for v in rows),0)
                src={'history':{arm:h}}
                h['audit']=[]
                for n in s.LIMITS:
                    p=s.incumbent(src,arm,n)
                    value=np.linalg.norm(fake(p)[0])
                    self.assertAlmostEqual(value,min(v['loss'] for v in rows[:n]))
                    h['audit'].append(dict(limit=n,selected=rows[n-1]['best'],
                        fit=rows[rows[n-1]['best']-1]['loss'],ref_fit=value,score=None,ref_score=None,timed=value))
                s.verify_trace(arm,h)
                self.assertEqual(sum(r['mode']=='uniform_probe' for r in rows),18 if arm=='explore' else 0)
                self.assertEqual(sum('mu' in r for r in rows),90 if arm in ('ei','explore') else 0)
                if arm=='local':
                    self.assertTrue(any(r['mode']=='probe0' for r in rows))
                    self.assertEqual([sum(r['start']==i for r in rows) for i in (1,2,3)],[34,33,33])
                rows[9]['best']=100
                with self.assertRaises(ValueError):
                    s.verify_trace(arm,h)

    def test_acquisition_failure(self):
        with patch.object(s,'GP',side_effect=ArithmeticError('mock')):
            h=s.search(DAY,'ei',fake)
        self.assertEqual(sum(r['mode']=='acquisition_failure' for r in h['rows']),90)
        self.assertLessEqual(h['rows'][-1]['best'],10)
        def unavailable(x):
            raise ArithmeticError('no inputs')
        h=s.search(DAY,'explore',unavailable)
        self.assertEqual(h['rows'][-1]['mode'],'insufficient_gp')
        self.assertIsNone(h['rows'][-1]['best'])

    def test_holdout_order(self):
        prepared=[]
        def panel(day,role):
            prepared.append(role)
            return pd.DataFrame(dict(line=np.arange(80)+(80 if role=='score' else 0),
                                     expiry=np.arange(80)%10,compatible=True)),'hash'
        def policy(day,arm,obj):
            self.assertEqual(prepared,['fit'])
            prepared.append(arm)
            prepared.pop()
            return {}
        from types import SimpleNamespace
        day=SimpleNamespace(d=DAY,retained_fit=80,score_total=80,score_ok=80,source_status='observed')
        with patch.object(s,'read_panel',side_effect=panel),patch.object(s,'surface',return_value=fake), \
                patch.object(s,'search',side_effect=policy) as solver,patch.object(s,'independent') as audit:
            s.job(0,[day],'check',SimpleNamespace(compiler='fixture'),0.)
            self.assertEqual(solver.call_count,4)
            audit.assert_called_once()
            self.assertEqual(prepared,['fit','score'])

    def test_time_series(self):
        index=pd.bdate_range('2020-12-01',periods=50).strftime('%Y-%m-%d')
        frame=pd.DataFrame({arm:np.arange(50)+i for i,arm in enumerate(s.ARMS)},index=index)
        frame['score_count']=1
        frame.loc[index[8],'ei']=np.nan
        results=list(s.paired(frame,'score',5))
        self.assertEqual(results[0]['matched'],49)
        self.assertEqual(results[0]['runs'],3)
        self.assertAlmostEqual(results[0]['gap'],2.)
        self.assertAlmostEqual(results[0]['quote_gap'],2.)
        self.assertTrue(all(v['holm']>=v['p'] for v in results))


if __name__=='__main__':
    unittest.main()
