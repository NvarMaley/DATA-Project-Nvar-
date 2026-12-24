"""Synthetic strike, spread and lineage checks. OpenAI Codex assisted."""
import tempfile
from pathlib import Path
import unittest
import duckdb
from spxv2.market_clean import FIELDS, monthly, digest


class MarketChecks(unittest.TestCase):
    def test_actual_adapter(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            path = root / '201001.txt'
            header = ', '.join('['+col+']' for col in FIELDS)
            rows = [header]
            for strike in ('70','130','5000.0000004','69.999','130.001','100','100'):
                row = dict.fromkeys(FIELDS,' ')
                row.update(QUOTE_UNIXTIME='1262638800',QUOTE_READTIME='2010-01-04 16:00',
                           QUOTE_DATE='2010-01-04',EXPIRE_DATE='2010-01-11',STRIKE=strike,
                           UNDERLYING_LAST='100',C_BID='0.1615',C_ASK='0.2185',
                           P_BID='1',P_ASK='1')
                rows.append(','.join(row.values()))
            path.write_text('\n'.join(rows)+'\n')
            (root/'output').mkdir()
            db=duckdb.connect()
            db.execute("set threads=1")
            db.execute("create table sessions as select date '2010-01-04' as day")
            info = dict(header=header,sha256=digest(path))
            result = monthly(db,path,info,7,root/'output',dict(maturity_days=[7,365]))
            self.assertEqual(result['first'],{'eligible':4,'invalid_contract':2,
                                              'moneyness':4,'ambiguous_pair':4})
            self.assertEqual(db.execute('select count(distinct line) from ledger').fetchone()[0],7)
            self.assertEqual(db.execute('select min(line),max(line) from raw').fetchone(),(2,8))
            with self.assertRaises(PermissionError):
                monthly(db,root/'202301.txt',info,7,root/'output',{})
            db.close()
