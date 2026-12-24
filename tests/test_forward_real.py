"""Synthetic no-leakage and counting counterexamples. OpenAI Codex assisted."""
import unittest
from datetime import date
import duckdb
import json
import math
from spxv2.stage import ROOT
from spxv2.forward_checks import chronology,check_transform
from spxv2.market_forward import temporal_guard,solve,price_table


class ForwardControls(unittest.TestCase):
    def setUp(self):
        self.db=duckdb.connect()
        self.addCleanup(self.db.close)
        self.db.execute("set threads=1")
        self.db.execute("""create table panel as select date '2019-11-01' d, date '2019-12-01' expiry,
            line,side,100 as spot,30 as days,cast(tick as decimal(18,6)) as k,
            timestamp '2019-11-01 16:00' as local_stamp,if(side='C',6+100-tick,6) as mid,
            1 as bid,1 as ask,'fit' as role,'eligible' as first_reason
            from (values (1,97),(2,98),(3,99),(4,100),(5,101),(6,102),(7,103)) t(line,tick)
            cross join (values ('C'),('P')) s(side)""")
        self.db.execute("""create table rates as select distinct d,expiry,days,
                        0.0 as rate_decimal,1.0 as discount from panel""")
        proposal=json.loads((ROOT/'config/acceptance.json').read_text())
        self.market=proposal['market']
        self.cal=proposal['calibration']
        self.periods=json.loads((ROOT/'config/scope.json').read_text())['periods']

    def test_nearest_only_and_equal_forward(self):
        solve(self.db,self.market,self.cal)
        fwd,q,chosen=self.db.execute('select fwd,carry,chosen from forwards').fetchone()
        self.assertEqual(chosen,[4,3,5,2,6])
        self.assertEqual((fwd,q),(100,0))
        self.assertAlmostEqual(self.db.execute('select sum(weight) from weighted').fetchone()[0],1)
        self.db.execute("delete from panel where line in (2,3,4,5,6)")
        solve(self.db,self.market,self.cal)
        self.assertEqual(self.db.execute('select used,fwd from forwards').fetchone(),(2,None))

    def test_all_score_expiry_is_saved(self):
        self.db.execute("update panel set role='score'")
        solve(self.db,self.market,self.cal)
        price_table(self.db,'scores','panel','forwards',0.5)
        self.assertEqual(self.db.execute("select count(*),count(*) filter(where verdict='no_forward') from scores").fetchone(),(14,14))
        self.assertEqual(self.db.execute("select count(*) from weighted").fetchone()[0],0)

    def test_transform_rejects_earlier_score_and_delayed_label(self):
        origin=date(2019,1,3)
        for role,end in [('score',origin),('fit',date(2019,1,5))]:
            with self.assertRaises(PermissionError):
                check_transform(origin,[(date(2019,1,2),role,end)],self.periods)
        check_transform(date(2020,1,3),[(origin,'fit',origin)],self.periods)
        self.assertEqual(chronology([origin,date(2019,1,4),date(2020,1,2)],self.periods),(1,1))

    def test_repeated_observations_and_year_cut(self):
        with self.assertRaises(ValueError):
            chronology([date(2019,1,2)]*2,self.periods)
        with self.assertRaises(PermissionError):
            temporal_guard(date(2022,12,30),date(2023,1,3),None,self.periods)

    def test_admission_never_uses_score_size(self):
        from spxv2.forward_readers import fit_reader,score_reader
        for reader in (fit_reader,score_reader):
            for month in ('202301','202201/../202312','201000','2022','2022-Q4'):
                with self.assertRaises(PermissionError):
                    reader(month)
        self.assertEqual(self.db.sql("select count(*) from panel where role='score'").fetchone()[0],0)
        self.cal=dict(self.cal,min_fit_quotes=2,min_fit_expiries=1)
        solve(self.db,self.market,self.cal)
        self.assertTrue(self.db.sql("select can_fit from supported_days").fetchone()[0])

    def test_duplicate_clock_and_no_plain_evaluation(self):
        self.db.execute("update panel set local_stamp=local_stamp+interval '1 minute' where side='P'")
        solve(self.db,self.market,self.cal)
        self.assertEqual(self.db.sql("select count(*) from forwards where fwd is not null").fetchone()[0],0)
        with self.assertRaises(PermissionError):
            check_transform(date(2023,1,3),[(date(2019,1,2),'fit',date(2019,1,2))],self.periods)
