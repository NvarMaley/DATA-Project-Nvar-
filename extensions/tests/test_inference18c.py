"""Synthetic tests for 18c. No production inputs, model fits or simulation streams."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import inference18c as m


def dates():
    return [dict(date=f'{2010+i//3}-02-{i%3+1:02}',group=i%3,stratum=i//3,size=1+i)
            for i in range(30)]


class Inference(unittest.TestCase):
    def test_rerank_matches_explicit_fractional_resamples(self):
        for n in (1, 20, 23, 249):
            x=np.random.default_rng(17).integers(-7,5,size=n).astype(float)
            rng=np.random.default_rng(83)
            sampled=np.vstack([rng.integers(n,size=(8,n)),np.full(n,np.argmin(x))])
            # Use 20 copies of each observation to split fractional mass exactly.
            expected=np.sort(np.repeat(x[sampled],20,axis=1),axis=1)[:,-n:].mean(1)
            counts=np.array([np.bincount(row,minlength=n) for row in sampled])
            np.testing.assert_allclose(m.tail_by_count(x,np.argsort(-x),counts),expected)
            np.testing.assert_allclose(m.risk(x[sampled]),expected)

    def test_strata_chunking_and_pairing(self):
        x=np.random.default_rng(9).normal(size=(2,291))
        x=np.vstack([x,x[0]+.75])
        sizes=(91,85,115)
        full=m.resample(x,sizes,1,0,39,batch=32)
        split=np.vstack([m.resample(x,sizes,1,0,1),m.resample(x,sizes,1,1,39,batch=7)])
        np.testing.assert_array_equal(full,split)
        np.testing.assert_allclose(full[:,2]-full[:,0],.75)
        for b in (0,21,38):
            rng=np.random.default_rng(np.random.SeedSequence([581801,1,b]))
            ix=np.r_[rng.choice(91,91),91+rng.choice(85,85),176+rng.choice(115,115)]
            np.testing.assert_allclose(full[b],m.risk(x[:,ix]))

    def test_auxiliary_missingness_costs_and_coverage(self):
        rows=np.tile(np.arange(60.),(57,1))
        rows[4:,0]=np.nan
        rows[7:,0]=0.
        rows[2,1]=np.nan
        fees=rows*0+2
        keep,d=m.describe(rows,fees)
        self.assertTrue(keep[0] and not keep[1])
        np.testing.assert_array_equal(d['sizes'],[19,20,20])
        self.assertEqual(d['available'][4,1],58)
        x=d['statistics']
        np.testing.assert_allclose(x[:,4],x[:,0]-2)
        np.testing.assert_allclose(x[:,5],x[:,0]+8)
        fees[0,0]=np.nan
        with self.assertRaises(ValueError):
            m.describe(rows,fees)

    def test_shared_training_seed_and_group_pick(self):
        point=np.tile(np.r_[7.,8.,9.,10.,np.tile(np.arange(10),5)],(30,1))
        point+=np.arange(30)[:,None]
        draws=np.repeat(point[:,None],67,axis=1)
        sample=m.combine(point,draws,np.arange(30)%3)
        ix=np.random.default_rng(581802).integers(10,size=(67,10))
        np.testing.assert_allclose(sample['joint'][:,:,4],np.arange(30)[:,None]+ix.mean(1))
        np.testing.assert_array_equal(sample['joint'][:,:,0],draws[:,:,0])
        np.testing.assert_allclose(sample['joint'][:,:,5],sample['joint'][:,:,4])
        np.testing.assert_allclose(sample['joint'],sample['seeds'])
        picked=np.random.default_rng(581803).integers(10,size=(67,3,10))
        for g in range(3):
            np.testing.assert_allclose(sample['stress'][g::3,:,0],7+g+3*picked[:,g,:].T)

    def test_holm_with_ties_missingness_and_thin_group(self):
        np.testing.assert_allclose(m.holm([.03,.01,.01,np.nan,.5]),[.09,.05,.05,np.nan,1.])
        rng=np.random.default_rng(15)
        point=rng.normal(size=(30,54,6))
        draws=rng.normal(size=(30,11,54))
        draws[0]=np.nan
        tables=m.compare(dates(),point,draws,np.arange(30)>0)
        stats=tables['contrasts']
        self.assertEqual(len(stats),144)
        self.assertEqual(stats.holm.isna().sum(),72)
        self.assertTrue(stats.loc[stats.group.isin([1,2]),'p'].notna().all())
        first=stats.iloc[0]
        self.assertEqual(first['first'],'guarded')
        expected=point[::3,1,0]-point[::3,0,0]
        self.assertAlmostEqual(first.gap,expected.mean())
        self.assertAlmostEqual(first.stratum_weighted,np.average(expected,weights=np.arange(1,31,3)))
        self.assertTrue(np.all(tables['omissions'].dates.isin([9,27])))

    def test_consolidation_replay_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,'DRAWS',9),patch.object(m,'MIN_STREAM',3):
            root=Path(tmp)
            gate=root/'gate.json'
            gate.write_text(json.dumps({'dates':dates()}))
            sha='1'*64
            for d in range(30):
                info=dict(**m.identity(gate,d,sha),source=f'{d:064x}')
                rng=np.random.default_rng(d)
                loss=rng.normal(size=(57,90))
                _,data=m.describe(loss,np.ones_like(loss))
                draws=rng.normal(size=(9,54))
                if d==0:
                    for a,b in [(0,4),(4,9)]:
                        path=root/'bootstrap/00'/f'{a:05d}-{b:05d}.npz'
                        m.store(path,dict(**info,first=a,stop=b),dict(**data,draws=draws[a:b]))
                    with self.assertRaises(ValueError):
                        m.assemble([path],info)
                    with self.assertRaises(ValueError):
                        m.assemble([path.parent/'00000-00004.npz']*2,info)
                    combined=m.pack(root,d,sha,gate)
                    np.testing.assert_array_equal(m.load(combined,info)[1]['draws'],draws)
                else:
                    m.store(m.packed(root,d),dict(**info,first=0,stop=9),dict(**data,draws=draws))
            def synthetic_ledger(root,d,sha,gate):
                loss=np.random.default_rng(d).normal(size=(57,90))
                _,data=m.describe(loss,np.ones_like(loss))
                return dict(source=f'{d:064x}'),data,loss[m.MAIN]
            with patch.object(m,'inputs',side_effect=synthetic_ledger) as ledger:
                m.merge(root,gate,sha)
                self.assertEqual(ledger.call_count,30)
                m.merge(root,gate,sha,verify=True,full=True)
                self.assertEqual(ledger.call_count,60)
            with patch.object(m,'resample',side_effect=AssertionError('Unexpected fresh paths')):
                result=m.merge(root,gate,sha,verify=True)
            self.assertEqual(len(result['seeds']),30*57)
            self.assertEqual(len(result['dates']),30*36)
            (root/'result/coverage.csv').write_text('corrupt')
            with self.assertRaises(ValueError):
                m.merge(root,gate,sha,verify=True)


if __name__=='__main__':
    unittest.main()
