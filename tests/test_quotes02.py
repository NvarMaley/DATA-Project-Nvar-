"""Check boundary screens, date restrictions and daily discount factors. Codex assisted."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import numpy as np
from spxv2.quote_examples import examples
from spxv2.quote_source import allow
from spxv2.carry_curve import curve_at


class QuoteCases(TestCase):
    def test_boundaries(self):
        d = examples()
        self.assertEqual(d.first_reason.tolist(),['eligible','eligible','spread','invalid_market',
            'zero_bid','missing_quote','moneyness','moneyness']+['ambiguous_pair']*4)
        self.assertEqual(d.iloc[0].rel,0.3)
        self.assertEqual(d.iloc[0].mid,10.)
        self.assertTrue(np.isnan(d.iloc[3].mid))
        self.assertEqual(d.iloc[4].nflags,2)
        self.assertEqual(d.iloc[1].rel,0.)

    def test_month_guard(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp)/'reads.jsonl'
            allow(['201001','202212'],log)
            for invalid in [['201001','201001'],[],['202301'],['202200'],['202213']]:
                with self.assertRaises(PermissionError):
                    allow(invalid,log)

    def test_discount_and_negative_rates(self):
        p = [-1.,0.,0.,0.,1.,2.]
        r,d = curve_at(p,7/365)
        self.assertEqual(r,-.01)
        self.assertAlmostEqual(d,np.exp(.01*7/365))
        with self.assertRaises(ValueError):
            curve_at(p,0.)
