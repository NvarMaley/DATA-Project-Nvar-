"""Illustrate the actual quote screen on controlled boundary cases. OpenAI Codex assisted."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import duckdb
from .market_clean import FIELDS, monthly
from .stage import ROOT, digest


def examples():
    # The example date is a Monday. At 16:00 New York time the UTC clock reads 21:00.
    cases = [
        (70,8.50,11.50,1,1),     # Relative spread exactly 30%, locked positive put
        (130,8.49,11.51,2,1),    # Strictly above 30%, crossed put
        (100,0,1,'',2),          # Zero call bid and missing put bid
        (131,9,10,9,10),         # Outside upper range
        (90,9,10,9,10),          # Two rows sharing an economic key
        (90,9,10,9,10),
    ]
    header = ', '.join('['+k+']' for k in FIELDS)
    lines = [header]
    for strike,cb,ca,pb,pa in cases:
        row = dict(QUOTE_UNIXTIME=1262638800,QUOTE_READTIME='2010-01-04 16:00',
                   QUOTE_DATE='2010-01-04',UNDERLYING_LAST=100,EXPIRE_DATE='2010-01-11',
                   DTE=7,STRIKE=strike,C_BID=cb,C_ASK=ca,P_BID=pb,P_ASK=pa)
        lines.append(', '.join(str(row.get(k,'')) for k in FIELDS))
    with TemporaryDirectory() as tmp, duckdb.connect(config={'threads':1}) as db:
        path = Path(tmp)/'201001.txt'
        path.write_text('\n'.join(lines)+'\n')
        folder = Path(tmp)/'monthly'
        folder.mkdir()
        db.execute("create table sessions as select date '2010-01-04' as day")
        db.execute("set timezone='UTC'")
        settings = json.loads((ROOT/'config/acceptance.json').read_text())['market']
        monthly(db,path,dict(header=header,sha256=digest(path)),len(cases),folder,settings)
        return db.sql('select line,side,days,k,bid,ask,mid,rel,ks,nflags,first_reason from ledger order by line,side').df()
