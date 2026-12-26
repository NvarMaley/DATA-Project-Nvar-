"""Timing and conditional paired uncertainty checks. Codex assisted."""
from pathlib import Path
import sys
import unittest
from xml.etree import ElementTree
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from regime20 import validate,load,coverage,bootstrap,interval_chart,GROUPS


class RegimeTests(unittest.TestCase):
    def test_cutoffs_and_clock(self):
        vix=pd.DataFrame(dict(d=['2020-02-10','2020-02-11','2020-02-12'],
                              obs=['2020-02-07','2020-02-10','2020-02-11'],
                              lag_vix=[19.99,20.,30.],regime=GROUPS))
        np.testing.assert_array_equal(validate(vix,vix.d),[3,1,1])
        with self.assertRaises(ValueError):
            validate(vix.assign(obs=vix.d),vix.d)
        with self.assertRaises(ValueError):
            validate(vix.assign(regime='below20'),vix.d)
        with self.assertRaises(ValueError):
            validate(vix,vix.d[::-1])

    def test_run_breaks_and_replicates(self):
        d=pd.DataFrame(dict(year=[2020]*7,matched=[1,1,1,0,1,1,1],
                            regime=[*GROUPS,'below20',*GROUPS],gap=[1,2,3,np.nan,1,2,3]))
        report=bootstrap(d,5,50)
        for field in ('gap','lo','hi'):
            np.testing.assert_allclose(report[field],[1.,2.,3.,2.])
        self.assertTrue((report.valid==50).all())

    def test_validation_reconciliation(self):
        vix,frames=load()
        table=coverage(frames)
        for p,d in frames.items():
            part=table[table.panel==p]
            self.assertEqual(part.scheduled.sum(),756)
            self.assertEqual(part.paired.sum(),d.matched.sum())
            self.assertAlmostEqual(np.average(part.gap,weights=part.days),d.gap.mean())
        data=pd.concat([bootstrap(d,5,50).assign(panel=p) for p,d in frames.items()])
        svg=ElementTree.fromstring(interval_chart(data))
        self.assertEqual(len(svg.findall('.//{http://www.w3.org/2000/svg}circle')),8)
