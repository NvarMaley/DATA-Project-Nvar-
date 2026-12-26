"""Standalone synthetic 2022 inputs only. Codex assisted."""
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
import duckdb
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import reserved15 as worker


def example(folder,missing=False,overlap=False):
    day='2022-04-12'
    dest=folder/day
    dest.mkdir()
    inputs={}
    with duckdb.connect(config={'threads':1}) as db:
        for role,n in [('fit',50),('score',25)]:
            offset=0 if role=='fit' or overlap else 100
            path=dest/(role+'.parquet')
            db.execute(f"""copy (with input as (select date '{day}' as d,
                (15+(i%5)*9)::int as days, (i+2+{offset})::bigint as line,
                2500.0 as spot, (2475+5*floor(i/5)) as k, 'C' as side, 45+.4*(i%5)*9-2*floor(i/5) as mid
                from range({0 if missing else n}) tbl(i)) select *, d+days as expiry,
                mid-0.5 as bid,mid+0.5 as ask,0.03::double as rate,0.015::double as carry,
                true as compatible,'{role}' as role,'unknown' as reporting_label from input order by line desc)
                to ? (format parquet)""",[str(path)])
            inputs[role]=worker.digest(path)
    return dict(date=day,source_status='missing' if missing else 'observed',inputs=inputs,
                retained_fit=0 if missing else 50,score_total=0 if missing else 25,
                score_ok=0 if missing else 25,engine='guarded')


class TestReserved(TestCase):
    def test_unapproved(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'tasks.json'
            path.write_text('{"approved":false}')
            with self.assertRaises(PermissionError):
                worker.assignment(path,worker.digest(path))
            with self.assertRaises(PermissionError):
                worker.assignment(path,'0'*64)

    def test_missing_and_receipt(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            task=example(folder,missing=True)
            result=worker.daily(folder,task)
            self.assertEqual(result['status'],'missing')
            self.assertEqual(result['starts'],[])
            self.assertEqual(result['score']['all_count'],0)
            target=folder/'example.json.gz'
            worker.save(target,result)
            self.assertEqual(json.loads(gzip.decompress(target.read_bytes())),result)
            with self.assertRaises(FileExistsError):
                worker.save(target,result)
            task['inputs']['fit']='0'*64
            with self.assertRaisesRegex(ValueError,'Changed fit'):
                worker.daily(folder,task)

    def test_both_engines(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            task=example(folder)
            for engine in ('scalar','guarded'):
                result=worker.daily(folder,dict(task,engine=engine))
                self.assertEqual(len(result['starts']),3)
                self.assertTrue(all(0<s['actual']<=100 for s in result['starts']))
                self.assertEqual(result['period'],'fixture')
                score=result['score']
                self.assertEqual(score['status'],'priced')
                self.assertEqual(len(score['predictions']),25)
                i=np.arange(25)
                error=np.array(score['predictions'])-(45+.4*(i%5)*9-2*np.floor(i/5))
                self.assertAlmostEqual(score['absolute'],abs(error).sum())
                self.assertAlmostEqual(score['squared'],error@error)
