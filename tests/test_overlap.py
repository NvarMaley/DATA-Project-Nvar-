"""Unlicensed structural counterexamples for 04. OpenAI Codex assisted."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import duckdb
from spxv2.overlap import crosswalk, sensitivity


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.db=duckdb.connect()
        self.db.execute("""create table a as
            select date '2022-07-01' d, date '2022-07-15' expiry, tick, 'C' as side,
              timestamp '2022-07-01 16:00:00' as local_stamp,100 as spot,1 as bid,2 as ask,
              row_number() over () as line,true as eligible,'AM' as proxy
            from (values (100000),(110000),(120000),(130000)) x(tick)""")
        self.db.execute("""create table labels as
            select d,expiry,tick,side,if(flag='AM','SPX','SPXW') as root,flag as settlement,
              cast(null as varchar) as stamp,'E' as style,cast(null as date) as last_day,
              100 as spot_b,1 as bid_b,if(tick=100000,null,3) as ask_b,
              if(flag='AM','SPX','SPXW')||'220715C'||lpad(tick::varchar,8,'0') as contract,
              row_number() over () as member_line
            from (select distinct d,expiry,side from a)
            cross join (values (100000,'PM'),(110000,'AM'),(110000,'PM'),(120000,'AM'),
                              (140000,'AM'),(140000,'PM')) b(tick,flag)""")
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.db.close)

    def test_unmatched_duplicate_and_mixed_labels(self):
        base=Path(self.temp.name)
        report=sensitivity(self.db,base,crosswalk(self.db,base,{'2022-07-01'}))
        self.assertEqual(report['cardinality'],[[0,2,1,0,2,0],[1,0,1,1,0,0],
                                               [1,1,2,2,2,2],[1,2,1,1,2,2]])
        self.assertEqual(report['discrepancies'],[2,1,0,0,2,1,1,0])
        self.assertEqual(report['masks'][:5],[4,2,0,0,2])
        self.assertEqual(len(report['matrix']),4)

    def test_nonempty_clock_requires_a_new_rule(self):
        self.db.execute("update labels set stamp='15:59'")
        with self.assertRaises(ValueError):
            crosswalk(self.db,Path(self.temp.name),{'2022-07-01'})

    def test_off_calendar_and_zero_days(self):
        self.db.execute("update a set d=date '2022-07-04' where tick=100000")
        self.db.execute("update a set expiry=d where tick=130000")
        report=crosswalk(self.db,Path(self.temp.name),{'2022-07-01'})
        self.assertEqual(report['a'],[4,2,2])
        self.assertEqual(report['off_calendar'],1)
