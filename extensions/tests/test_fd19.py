"""Exercise and lag checks for the SPY scenario. OpenAI Codex assisted."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from fd19 import solve,checks
import panel19 as p


class Exercise(unittest.TestCase):
    def test_analytic(self):
        self.assertLess(checks()[0],.01)

    def test_event_order(self):
        y=solve([[100,90,.2,.04,1,90,1,1,0,5],[100,90,.2,.04,1,90,1,1,1,5],
                 [100,125,.2,.06,-1,30,1,0,0,0]])
        self.assertTrue(y[0,2]<10<y[1,2])
        self.assertTrue(y[2,3]<y[2,2]<25)

    def test_invalid_grid(self):
        for ev in [-1,.5,31]:
            with self.assertRaises(ValueError):
                solve([[100,90,.2,.04,1,30,1,1,ev,1]])

    def test_calendar(self):
        d=p.clock()
        self.assertEqual(len(p.MONTHS),204)
        self.assertFalse(any(m.startswith('2023') for m in p.MONTHS))
        self.assertEqual(p.dates('2008-03-19','2008-03-22')[1:],(1,[(0,1)]))
        self.assertEqual(p.dates('2008-03-20','2008-03-22')[2],[])
        for name in ('rate_day','vintage1','vintage2','vintage3','vintage4'):
            self.assertTrue((d[name]<d.index).all())
        for year in range(2008,2026):
            for ex,_ in p.exdates(year):
                if ex.isoformat()<=d.index[-1]:
                    self.assertIn(ex.isoformat(),d.index)
                    self.assertIn(p.previous(ex).isoformat(),d.index)


if __name__=='__main__':
    unittest.main()
