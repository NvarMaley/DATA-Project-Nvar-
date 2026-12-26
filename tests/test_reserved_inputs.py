"""Synthetic December 2022 only. Never load or release held-out quotes. Codex assisted."""
import csv
import inspect
import json
from datetime import date,datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zoneinfo import ZoneInfo
import duckdb
from spxv2 import reserved_inputs as adapter
from spxv2 import market_clean


def fixture(src):
    """Two eligible sides on each of 51 strikes with exact zero-rate forward 2500."""
    day=date(2022,12,12)
    tick=datetime(2022,12,12,16,tzinfo=ZoneInfo('America/New_York'))
    with (src/'202212.txt').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['['+field+']' for field in adapter.FIELDS])
        for k in range(2475,2526):
            c,p=50+(2500-k)/2,50+(k-2500)/2
            row=dict(QUOTE_UNIXTIME=int(tick.timestamp()),QUOTE_READTIME='2022-12-12 16:00:00',
                QUOTE_DATE=day,UNDERLYING_LAST=2500,EXPIRE_DATE='2022-12-30',DTE=18,
                C_BID=c-.5,C_ASK=c+.5,C_VOLUME=3,STRIKE=k,P_BID=p-.5,P_ASK=p+.5,P_VOLUME=8)
            writer.writerow([row.get(k,'') for k in adapter.FIELDS])
    rates=src/'gsw.csv'
    rates.write_text('Date,BETA0,BETA1,BETA2,BETA3,TAU1,TAU2,SVENY01\n'
                    '2022-12-09,0,0,0,0,1,2,0\n2022-12-12,5,0,0,0,1,2,5\n')
    return {day:'observed',date(2022,12,13):'missing'},adapter.history(rates)


class ReservedInputs(TestCase):
    def test_gate_rejects_before_any_market_read(self):
        with TemporaryDirectory() as tmp:
            release=Path(tmp)/'example.json'
            release.write_text('{"approved":false}')
            with self.assertRaises(PermissionError):
                adapter.prepare(release,adapter.digest(release))
            with self.assertRaises(PermissionError):
                adapter.release_record(release,'0'*64)

    def test_screen_sql(self):
        def sql(f):
            text=inspect.getsource(f)
            return text[text.index('    db.execute("""create or replace temp table pairs'):text.index("    db.execute(sql,market['maturity_days'])")]
        self.assertEqual(sql(market_clean.monthly),sql(adapter.clean))

    def test_columns_and_carry(self):
        with TemporaryDirectory() as tmp,duckdb.connect(config={'threads':1}) as db:
            src=Path(tmp)
            scheduled,rates=fixture(src)
            out=src/'result'
            trace=adapter.make_inputs(db,out,src,scheduled,rates,
                                      json.loads(adapter.CONFIG.read_text()),['202212'])
            self.assertEqual(trace['202212']['first'],{'eligible':102})
            self.assertEqual(db.sql('select observation from rates').fetchone()[0],date(2022,12,9))
            forward,carry=db.sql('select fwd,carry from forwards').fetchone()
            self.assertAlmostEqual(forward,2500.)
            self.assertAlmostEqual(carry,0.)
            self.assertEqual(db.sql('select count(*) from scored join weighted using(line)').fetchone()[0],0)
            self.assertGreater(db.sql('select count(*) from scored').fetchone()[0],0)
            self.assertEqual(db.sql("select count(*) from panel where reporting_label<>'unknown'").fetchone()[0],0)
            self.assertEqual(db.sql("select raw_sides,reason from daily where source_status='missing'").fetchone(),(0,'missing'))
            self.assertEqual(db.sql("select count(*) from daily").fetchone()[0],2)

    def test_no_prior_curve(self):
        with TemporaryDirectory() as tmp,duckdb.connect(config={'threads':1}) as db:
            src=Path(tmp)
            scheduled,rates=fixture(src)
            rates.pop(date(2022,12,9))
            with self.assertRaisesRegex(ValueError,'Missing prior rate'):
                adapter.make_inputs(db,src/'out',src,scheduled,rates,
                                    json.loads(adapter.CONFIG.read_text()),['202212'])
