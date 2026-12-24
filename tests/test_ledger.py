"""OpenAI Codex assisted with counterexamples for cleaning and interest rates."""
import json
from pathlib import Path
from datetime import date, datetime, timedelta, timezone
from unittest import TestCase,main
from math import exp
from spxv2.stage import ROOT
from spxv2.quote_ledger import partition, attrition, panel_demo, fixture_partition, arrow_free_roundtrip
from spxv2.carry_curve import choose_curve, curve_at

MARKET=json.loads((ROOT/'config/acceptance.json').read_text())['market']
DAY=date(2018,1,2)


class Ledger(TestCase):
    def setUp(self):
        self.base=fixture_partition()[0]

    def run_pair(self,**change):
        return partition([{**self.base,**change}],{DAY},MARKET)

    def test_clean_price_and_hand_units(self):
        x,y=self.run_pair()
        self.assertEqual((x['mid'],x['relative_spread'],x['tau']),(10.,.2,30/365))
        self.assertEqual((x['pair'],x['role']),(y['pair'],y['role']))
        self.assertEqual(y['volume'],0.0)
        self.assertTrue(y['eligible'])

    def test_rejections_are_not_silently_dropped(self):
        for value in ['-', '12,000','1e-3','99.0001','99abc','Infinity',None,'',True]:
            with self.subTest(strike=value):
                x,y=self.run_pair(strike=value)
                self.assertFalse(x['eligible'] or y['eligible'])
                self.assertEqual(x['role'],'unassigned')

    def test_role_unchanged_when_price_changes(self):
        original=self.run_pair()
        changed=self.run_pair(cb='22',ca='11')
        self.assertEqual(original[0]['role'],changed[0]['role'])
        self.assertFalse(changed[0]['eligible'])
        self.assertTrue(changed[1]['eligible'])

    def test_collision_across_partitions(self):
        duplicate=dict(self.base,archive='different',strike='100.000')
        out=partition(iter([self.base,duplicate]),{DAY},MARKET)
        self.assertEqual(attrition(out)['all_flags']['ambiguous_pair'],4)
        with self.assertRaises(ValueError):
            partition([self.base,self.base],{DAY},MARKET)

    def test_missing_volume_is_not_zero(self):
        x,y=self.run_pair(cv='not available')
        self.assertTrue(x['eligible'] and x['volume_issue'])
        self.assertIsNone(x['volume'])
        self.assertFalse(y['volume_issue'])

    def test_reject_unexpected_period(self):
        for stamp in ['2023-01-01','2020-01-02','2009-12-31',None]:
            with self.assertRaises(ValueError):
                self.run_pair(asof=stamp)
        with self.assertRaises(ValueError):
            partition([self.base],{DAY,date(2020,1,1)},MARKET)

    def test_full_population_and_sensitivity(self):
        sides,panel=panel_demo(MARKET)
        self.assertEqual([v['eligible'] for v in panel.values()],[18,17,14,16,12])
        self.assertEqual(len(sides),38)
        for result in panel.values():
            self.assertEqual(sum(result['first'].values()),38)
            self.assertGreater(sum(result['all_flags'].values()),38-result['eligible'])
        for wrong in (sides[:-1],sides+sides[:1]):
            with self.assertRaises(ValueError):
                attrition(wrong)

    def test_time_syntax_and_calendar(self):
        for value in ('240000','12:03','16:16:00',None,'09:29:59','09:45:00+01:00'):
            self.assertEqual(self.run_pair(quote_time=value)[0]['first'],'invalid_time')
        self.assertEqual(self.run_pair(asof='2018-01-06')[0]['first'],'off_calendar')

    def test_reopening_preserves_every_column(self):
        sides,panel=panel_demo(MARKET)
        self.assertEqual(arrow_free_roundtrip(sides),len(sides))
        sides[0]['source_revision']='unknown-extra-column'
        with self.assertRaises(ValueError):
            arrow_free_roundtrip(sides)

    def test_duplicate_across_two_separately_loaded_files(self):
        a=self.run_pair()
        b=self.run_pair(archive='B')
        with self.assertRaises(ValueError):
            attrition(a+b)

    def test_invalid_terms_do_not_disqualify_regular_pair(self):
        rogue=dict(self.base,archive='B',multiplier='50')
        out=partition([self.base,rogue],{DAY},MARKET)
        self.assertEqual([r['eligible'] for r in out],[True,True,False,False])
        self.assertTrue(all(r['role']=='unassigned' for r in out[2:]))
        role_convention=partition([dict(self.base,series='SPX'),dict(self.base,archive='B',series='SPXW')],{DAY},MARKET)
        self.assertTrue(all('ambiguous_pair' in r['flags'] for r in role_convention))

    def test_moneyness_cannot_round_inward(self):
        x,_=self.run_pair(strike='6999999999.999',spot='9999999999.99857143')
        self.assertFalse(x['eligible'])
        self.assertFalse(x['within_band'])
        self.assertIn('moneyness',x['flags'])
        from decimal import localcontext
        with localcontext() as ctx:
            ctx.prec=7
            outside,_=self.run_pair(strike='6999999999.999',spot='9999999999.99857143')
            self.assertFalse(outside['within_band'])
            self.assertIn('moneyness',outside['flags'])
        y,_=self.run_pair(strike='7000000000',spot='9999999999.99999999')
        self.assertTrue(y['eligible'])

    def test_equivalent_cutoffs(self):
        from zoneinfo import ZoneInfo
        for month in [1,7]:
            ny=ZoneInfo('America/New_York')
            t=datetime(2018,month,10,20,tzinfo=ny)
            old=dict(observation=t-timedelta(days=1),release=t-timedelta(hours=12))
            same=dict(observation=t-timedelta(hours=5),release=t-timedelta(hours=4))
            for clock in (t,t.astimezone(timezone.utc)):
                self.assertEqual(choose_curve([same,old],clock),old)

    def test_rate_units_discount_and_tenor(self):
        for points in [-1,0,2,5]:
            for t in [1e-10,0.25,1.,2.]:
                r,discount=curve_at((points,0,0,0,2,3),t)
                self.assertAlmostEqual(r,points/100)
                self.assertAlmostEqual(discount,exp(-t*points/100))
        for t in [0,-1,float('nan')]:
            with self.assertRaises(ValueError):
                curve_at((1,0,0,0,1,1),t)

    def test_release_lag(self):
        t=datetime(2018,1,10,16,tzinfo=timezone.utc)
        day=timedelta(days=1)
        old={'observation':t-3*day,'release':t-2*day}
        unknown={'observation':t-day,'release':None}
        late={'observation':t-day,'release':t}
        self.assertEqual(choose_curve([old,late,unknown],t),old)
        for sample in [[unknown],[late],[old,old]]:
            with self.assertRaises(ValueError):
                choose_curve(sample,t)



    def test_external_precision_cannot_merge_strikes(self):
        from decimal import localcontext, getcontext
        before=getcontext().prec
        with localcontext() as ambient:
            ambient.prec=7
            good=self.run_pair(strike='5000',spot='5000')
            bad=self.run_pair(strike='5000.0004',spot='5000')
            self.assertTrue(good[0]['eligible'])
            neighbour=self.run_pair(strike='5000.001',spot='5000')
            self.assertTrue(neighbour[0]['eligible'])
            self.assertNotEqual(neighbour[0]['pair'],good[0]['pair'])
            self.assertEqual([r['first'] for r in bad],['invalid_contract']*2)
            self.assertTrue(all(not r['eligible'] and r['pair'] is None for r in bad))
            self.assertEqual(getcontext().prec,7)
        self.assertEqual(getcontext().prec,before)

    def test_rejected_before_spread_check(self):
        for bid,ask in [('10','9'),('0','0'),('-1','1')]:
            call,put=self.run_pair(cb=bid,ca=ask)
            self.assertFalse(call['eligible'])
            self.assertEqual(call['first'],'invalid_market')
            self.assertIsNone(call['mid'])
            self.assertIsNone(call['relative_spread'])
            self.assertIsNone(call['within_spread'])
            self.assertNotIn('spread',call['flags'])
            self.assertTrue(put['eligible'])

        zero,_=self.run_pair(cb='0',ca='1')
        self.assertEqual(zero['first'],'zero_bid')
        self.assertEqual(zero['mid'],.5)
        self.assertEqual(zero['relative_spread'],2.)

    def test_two_year_svensson_nonflat(self):
        # Claude Desktop proposed the two-year case. Codex rechecked it using an integral.
        from math import fsum
        from math import exp
        params=(4,-2,3,1,1,4)
        rate,df=curve_at(params,2)
        forward=lambda u:(4-2*exp(-u)+3*u*exp(-u)+(u/4)*exp(-u/4))/100
        intervals=512
        h=2/intervals
        integral=h/3*fsum((1 if j in (0,intervals) else 4 if j%2 else 2)*forward(j*h)
                           for j in range(intervals+1))
        self.assertAlmostEqual(rate,integral/2,places=11)
        self.assertAlmostEqual(df,exp(-integral),places=11)
        with self.assertRaises(ValueError):
            curve_at(params,2,convention='par_yield')

    def test_loss_of_a_whole_pair(self):
        from spxv2.quote_ledger import verify_original
        sides=self.run_pair()
        with self.assertRaises(ValueError):
            verify_original([self.base],[])
        self.assertEqual(verify_original([self.base],sides),2)
        with self.assertRaises(ValueError):
            verify_original([dict(self.base,cb='0')],sides)

    def test_subtle_type_drift(self):
        from spxv2.quote_ledger import verify_schema
        import duckdb
        with duckdb.connect() as con:
            con.execute('SELECT CAST(30 AS DOUBLE) as days')
            with self.assertRaises(ValueError):
                verify_schema(con.description)

    def test_fold_and_release_at_quote(self):
        from zoneinfo import ZoneInfo
        ny=ZoneInfo('America/New_York')
        origin=datetime(2018,11,3,15,tzinfo=ny)
        earlier=datetime(2018,11,4,1,50,fold=0,tzinfo=ny)
        later=datetime(2018,11,4,1,10,fold=1,tzinfo=ny)
        t=datetime(2018,11,4,16,tzinfo=ny)
        a=dict(observation=origin,release=earlier)
        b=dict(observation=origin,release=later)
        self.assertIs(choose_curve([a,b],t),b)
        with self.assertRaises(ValueError):
            choose_curve([dict(a,release=t)],t)
        before=dict(a,release=t-timedelta(microseconds=1))
        after=dict(a,release=t+timedelta(microseconds=1))
        self.assertIs(choose_curve([after,before],t),before)

if __name__=='__main__':
    main()
