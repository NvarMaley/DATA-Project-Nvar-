"""Independent worked cash checks for stage 16. Codex assisted."""
import unittest
import numpy as np
from spxv2.hedge_ledger import ledger, tail, matched_tail, coupled_paths


class Ledger(unittest.TestCase):
    def test_hand(self):
        rate=np.log(1.01)*365
        case=ledger([[100,110,105]],[[.5,.6]],6,100,rate,.0365,maturity=2/365)
        initial=6-50-.005
        reset=initial*1.01+.005-11-.0011
        close=reset*1.01+.0066+63-.0063-5
        np.testing.assert_allclose(case['cash'],[[initial,reset,close]])
        np.testing.assert_allclose(case['loss'],[-100*close])
        np.testing.assert_allclose(case['fees'],[[.005,.0011,.0063]])

    def test_premium_and_frequency(self):
        s=np.array([[100,100,100,100]])
        h=np.array([[.5,.7,.8]])
        first=ledger(s,h,2,100,0.,0.,interval=5)
        self.assertAlmostEqual(first['loss'][0],-199.)
        self.assertEqual(first['holding'][0,-1],0.)
        np.testing.assert_allclose(first['trade'],[[.5,0,0,-.5]])
        gross=ledger(s,h,2,100,.02,.03,fee_bps=0)
        self.assertTrue(np.all(gross['fees']==0))
        change=ledger(s,h,3,100,.02,.03,fee_bps=0)
        self.assertAlmostEqual((change['loss']-gross['loss'])[0],-100*np.exp(.02*30/365))
        with self.assertRaises(ValueError):
            ledger(s,s,0,100,0,0)

    def test_tail(self):
        for level,mass in ((.95,1500),(.975,750),(.99,300)):
            q=tail(np.ones(30000),level)
            self.assertEqual(q['mass'],mass)
            self.assertAlmostEqual(q['es'],1.)
        q=tail([1,2,2,4],.625)
        np.testing.assert_allclose(q['weights'],[0,.25,.25,1])
        self.assertAlmostEqual(q['es'],5/1.5)
        pair=matched_tail([1,2,3,4],[4,3,2,1],.75)
        self.assertEqual(pair['es_gap'],0)
        self.assertEqual(pair['paired_change_es'],3)

    def test_raw_variance(self):
        args=(2500,[.0025,1,.04,1.8,-.5],.01,.02,271005,100)
        samples=list(coupled_paths(*args))
        self.assertEqual([g[0] for g in samples],[30,60,120])
        self.assertTrue((samples[0][2]<0).any())
        for (_,s,v),(_,again,other) in zip(samples,coupled_paths(*args)):
            np.testing.assert_array_equal(s,again)
            np.testing.assert_array_equal(v,other)
