"""OpenAI Codex drafted these counterexamples to catch cleaning and leakage bugs."""
import json
from datetime import date, timedelta
from unittest import TestCase, main
from spxv2.stage import ROOT
from spxv2.paired import paired_example,normalise_fixture
from spxv2.quotes import screen, assign_pair, implied_forward, parity_demo

MARKET = json.loads((ROOT / 'config/acceptance.json').read_text())['market']
DAY = date(2018, 1, 2)
BASE = dict(date=DAY, expiry=DAY+timedelta(days=30), side='P', in_calendar=True,
            ambiguous=False, spot=100, strike=100, bid=10, ask=11)


class Quotes(TestCase):
    def test_closed_maturity_interval(self):
        for days, accepted in [(0,False),(6,False),(7,True),(365,True),(366,False)]:
            self.assertEqual(screen(dict(BASE,expiry=DAY+timedelta(days=days)), MARKET)['eligible'],accepted)

    def test_strike_and_relative_spread_endpoints(self):
        for k, accepted in [(69.9,False),(70,True),(130,True),(130.01,False)]:
            self.assertEqual(screen(dict(BASE,strike=k),MARKET)['eligible'],accepted)
        self.assertTrue(screen(dict(BASE,bid=85,ask=115),MARKET)['eligible'])
        self.assertFalse(screen(dict(BASE,bid=85,ask=116),MARKET)['eligible'])

    def test_nonfinite_or_unparseable(self):
        for field in ('strike','spot','ask','bid'):
            for bad in (float('nan'),-float('inf'),True,None,'na'):
                self.assertFalse(screen(dict(BASE,**{field:bad}),MARKET)['eligible'])

    def test_pair_reconciliation(self):
        out,counts = paired_example(MARKET)
        self.assertEqual(len(out), sum(counts.values()))
        self.assertEqual(counts['ambiguous_series'],4)
        self.assertEqual(counts['eligible'],3)
        self.assertEqual(len({tuple(r['physical']) for r in out}),12)
        for first,second in zip(out[::2],out[1::2]):
            self.assertEqual(first['role'],second['role'])
            self.assertEqual(first['pair'],second['pair'])

    def test_key_coverage(self):
        pairs = [assign_pair(str(i),MARKET) for i in range(500)]
        self.assertEqual(set(pairs),{'fit','score'})
        self.assertEqual(pairs,[assign_pair(str(i),MARKET) for i in range(499,-1,-1)][::-1])

    def test_no_silent_column_loss(self):
        with self.assertRaises(ValueError):
            normalise_fixture([dict(unknown='1')],{DAY},MARKET)

    def test_no_carry_from_score(self):
        self.assertEqual(parity_demo(MARKET)[:2],(100,0))
        rows=[dict(role='fit',strike=k,call=105-k,put=5) for k in [99,100,101]]
        for sample in (rows[:2],rows+[rows[0]],[dict(r,role='score') for r in rows]):
            with self.assertRaises(ValueError):
                implied_forward(sample,100,0,30/365,MARKET)

    def test_unknown_calendar_or_series(self):
        for field in ('in_calendar','ambiguous'):
            for bad in (None, 'false', 0):
                self.assertFalse(screen(dict(BASE, **{field:bad}), MARKET)['eligible'])

    def test_expiry_ordering_and_missing_days(self):
        for day in (None,'2018-01-02',BASE['expiry'],BASE['expiry']+timedelta(days=1)):
            self.assertFalse(screen(dict(BASE,date=day),MARKET)['eligible'])

    def test_invalid_role_does_not_disappear(self):
        pairs=[dict(role='fit',strike=k,call=105-k,put=5) for k in (99,100,101)]
        with self.assertRaises(ValueError):
            implied_forward(pairs+[dict(role='mislabeled')],100,0,30/365,MARKET)

    def test_calendar_and_competing_flags(self):
        result=screen(dict(BASE,in_calendar=False,ambiguous=True,ask=-1),MARKET)
        self.assertEqual(result['first'],'invalid_market')
        self.assertEqual(result['flags'],['invalid_market','off_calendar','ambiguous_series'])


if __name__ == '__main__':
    main()
