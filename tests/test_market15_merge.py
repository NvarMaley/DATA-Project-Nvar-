"""Coverage and serial-dependence regression tests. Codex assisted."""
import unittest
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from merge15 import runs, sample_year, stats, holm, contrast


class TestMarketMerge(unittest.TestCase):
    def test_joint_coverage(self):
        p=np.array([[1.,np.nan,7.],[1.,2.,8.],[.5,3.,9.]])
        mid=np.array([1.,2.,3.])
        result=stats(p,mid,mid-.5,mid+.5,np.array([True,True,False]))
        self.assertEqual((result['eligible'],result['matched'],result['mlp_priced']),(2,1,2))
        self.assertEqual(result['mlp_abs'],.5)
        self.assertEqual(result['mlp_hits'],1)
        with self.assertRaises(ValueError):
            stats(p[:2],mid,mid-.5,mid+.5,np.ones(3,dtype=bool))

    def test_gap_and_year_splits(self):
        parts=runs(np.array([1,1,1,1,1,1,1,2,2]),np.array([1,1,1,0,1,1,1,1,1],bool))
        self.assertEqual([list(a) for a in parts],[[0,1,2],[4,5,6],[7,8]])
        blocks=sample_year(parts[:2],3,100,np.random.default_rng(1)).reshape(-1,3)
        self.assertEqual(set(map(tuple,blocks)),{(0,1,2),(4,5,6)})
        small=sample_year(parts[2:],10,20,np.random.default_rng(1))
        np.testing.assert_array_equal(small,np.tile([7,8],(20,1)))

    def test_contrasts(self):
        df=pd.DataFrame(dict(date=['2020-01-02','2020-01-03','2021-01-04'],
                             matched=[2,0,4],scalar_abs=[2.,0.,4.],
                             guarded_abs=[4.,0.,8.],mlp_abs=[6.,0.,12.]))
        table=contrast(df,5,reps=50)
        for key in ('lo','hi','gap','short_contribution'):
            np.testing.assert_allclose(table[key],[1,2,1])
        np.testing.assert_allclose(holm([.5,.01,.03]),[.5,.03,.06])
