"""Small-array integrity checks for evaluation and paired tail inference."""
import sys
from pathlib import Path
import unittest
import numpy as np
import tempfile
import pandas as pd
import duckdb
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import evaluate18 as e

class Evaluation(unittest.TestCase):
    def test_fractional(self):
        for n in [5,20,21,23,78,200,201]:
            x=np.arange(3*n,dtype=float).reshape(3,n)
            x[0,-3:]=100
            np.testing.assert_allclose(e.upper(x),[e.p.tail(row,.95)['es'] for row in x])

    def test_matched(self):
        rng=np.random.default_rng(7)
        base=rng.normal(size=101)
        losses={name:[base] for name in e.DELTA}
        for kind,obj in e.p.ARMS:
            losses[kind+'_'+obj]=[base+i for i in (1,2,3)]
        frame=e.contrasts(losses,np.arange(len(base))%3,draws=19)
        self.assertEqual(len(frame),20)
        for col in ('gap','low','high'):
            np.testing.assert_allclose(frame[col],np.where(frame.reference.isin(e.DELTA),2.,0.),atol=1e-12)

    def test_parquet(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            path=Path(folder)/'test.parquet'
            df=pd.DataFrame(dict(x=[1,2]))
            e.parquet(df,path)
            with duckdb.connect() as con:
                pd.testing.assert_frame_equal(con.execute('SELECT * FROM read_parquet(?)',[str(path)]).df(),df)


if __name__=='__main__':
    unittest.main()
