"""Regression tests for paired risk sensitivities. OpenAI Codex assisted."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import merge_diagnostic17 as m
from spxv2.hedge_ledger import tail


class Diagnostics(unittest.TestCase):
    def test_fractional_mass(self):
        rng=np.random.default_rng(94)
        for n in (1,11,20,21,59,100,211):
            x=rng.integers(-6,15,size=(4,n)).astype(float)
            np.testing.assert_allclose(m.es(x),[tail(a,.95)['es'] for a in x],atol=1e-12)

    def test_paired_contrasts_and_exclusions(self):
        seeds=np.repeat([371005,371006,371007],31)
        loss=np.random.default_rng(21).normal(size=(1,2,len(seeds)))+np.arange(8)[:,None,None]
        loss[2,:,8]=np.nan
        loss[6,:,5:7]=np.nan
        for group,n,expected in [('Refinement',92,[1,1,1,0,0,0]),('Exposure',91,[1,6,7,-5,-6,-1])]:
            panel,table=m.paired(loss,seeds,group,reps=31)
            self.assertTrue((panel.Common==n).all())
            for column in ('Gap','Low','High'):
                np.testing.assert_allclose(table[column],expected,atol=1e-12)
        loss[4,:,:31]=np.nan
        with self.assertRaises(ValueError):
            m.paired(loss,seeds,'Refinement',reps=1)

    def test_platform_check(self):
        import io,json
        manifest=json.dumps([dict(job=j,source='key',compiler='old',sha256=f'{j:064x}') for j in range(120)])
        original=dict(source='key',config='cfg',seeds=np.repeat([371005,371006,371007],10000),boundary=np.zeros((30000,30),bool),
                      loss=np.zeros((8,2,30000)),diff=np.zeros((30000,30)),flags=np.zeros((5,30000,30),np.int8),error=np.zeros(8),manifest=manifest)
        buf=io.BytesIO()
        np.savez_compressed(buf,**original)
        other=dict(original,manifest=manifest.replace('old','new'),loss=np.ones_like(original['loss'])*1e-8)
        buf.seek(0)
        m.compare(other,buf)
        for k,bad in [('loss',np.ones_like(original['loss'])),('flags',np.full_like(original['flags'],3)),('error',np.full(8,1e-3)),('manifest','[]')]:
            with self.subTest(field=k),self.assertRaises((ValueError,AssertionError)):
                buf.seek(0)
                m.compare({**other,k:bad},buf)

    def test_identity_and_masks(self):
        z=dict(job=1,seed=371005,source='ref',path=np.arange(250)+250,
               positions=np.zeros((8,250,30)),losses=np.zeros((8,2,250)),
               error=np.zeros(8),status=np.zeros((5,250,30)))
        def verify():
            m.verify_block(z,1,'ref',371005)
        verify()
        z['status'][3,1,4]=2
        with self.assertRaises(AssertionError):
            verify()
        z['positions'][2,1,4]=np.nan
        with self.assertRaises(AssertionError):
            verify()
        z['losses'][2,:,1]=np.nan
        verify()
        z['error'][0]=2e-6
        with self.assertRaises(ValueError):
            verify()
        z['error'][0]=0.
        z['path'][2]=9000
        with self.assertRaises(AssertionError):
            verify()


if __name__=='__main__':
    unittest.main()
