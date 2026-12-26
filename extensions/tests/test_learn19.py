"""Synthetic controls only. OpenAI Codex assisted."""
from pathlib import Path
from unittest.mock import patch
import contextlib
import io
import json
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import learn19 as e


def fake(n):
    rng=np.random.default_rng(29)
    return pd.DataFrame(dict(side=rng.choice([-1,1],n),events=0,lag=-1,cash=0.,k=rng.uniform(80,120,n),
                             spot=100.,days=30,delay=1,rate=.04,vol=rng.uniform(.1,.3,n)))


class Checks(unittest.TestCase):
    def test_inputs(self):
        f=fake(10)
        initial=e.features(f)
        for k in ['margin','decision','tolerance','censored','c100','c200','c400','european']:
            f[k]=10.
        np.testing.assert_array_equal(e.features(f),initial)
        f.loc[1,'cash']=.3
        with self.assertRaises(ValueError):e.features(f)
        f.loc[1,['lag','events']]=[0,1]
        self.assertEqual(e.features(f)[1,-1],.003)
        f['expiration']='2015-11-01'
        f.loc[2,'expiration']='2016-01-01'
        self.assertEqual(len(e.clear(f,2015)),9)

    def test_gp(self):
        f=fake(650)
        x=e.features(f)
        x=(x-x.mean(0))/np.maximum(x.std(0),1e-8)
        y=(f.k>100).to_numpy().astype(int)
        with contextlib.redirect_stdout(io.StringIO()):
            state,diag=e.gp_fit(x,y)
        self.assertEqual(len(diag),5)
        self.assertEqual(state['z'].shape[0],512)
        self.assertTrue(np.all(np.diff([r['bound'] for r in diag])>=-1e-5))
        a,r=e.projection(x[:12],state)
        direct=e.kernel(x[:12],state['z'])@np.linalg.inv(e.kernel(state['z'],state['z'])+1e-6*np.eye(512))
        np.testing.assert_allclose(a@a.T,direct@e.kernel(state['z'],x[:12]),atol=1.e-7)
        m,v=e.moments(a,r,state['mean'],state['factor'])
        np.testing.assert_allclose(v,np.diag(a@state['factor']@state['factor'].T@a.T)+r)
        p=e.gp_predict(x,state)
        self.assertGreater(p[y==1].mean(),p[y==0].mean())
        np.testing.assert_allclose(e.logistic_normal(m,v)+e.logistic_normal(-m,v),1.)

    def test_boost_calibration(self):
        f=fake(660)
        x=e.features(f)
        y=(f.k>100).to_numpy().astype(int)
        model=e.tree_fit(x,y)
        p=e.tree_predict(x,model)
        self.assertEqual(len(model['rules']),200)
        beta,_=e.calibrate(p,f.side.to_numpy(),y)
        self.assertGreater(beta[1],0)
        with self.assertRaises(ValueError):e.calibrate(p,f.side.to_numpy(),y*0)

    def test_actions(self):
        p=np.array([1.,.6,.6,.3])
        self.assertEqual(e.threshold(p,np.array([0.,-1.,1.,-1.])),e.NEVER)
        self.assertEqual(e.threshold(p,np.array([1.,2.,-1.,-2.])),.6)
        with self.assertRaises(ValueError):e.threshold(p+1,np.ones(4))
        f=pd.DataFrame(dict(date='2024-01-02',side=1,margin=[1.,-2.,.001,np.nan],decision=[1,0,-1,-2],
                            censored=[False,True,False,False],tree=p,gp=p))
        d,b,c=e.summarise(f,{'1':{'tree':.6,'gp':.6}})
        self.assertEqual(d.query("mask=='clear' and method=='tree'").regret.item(),200)
        self.assertEqual(d.query("mask=='clear' and method=='never'").regret.item(),100)
        self.assertEqual(d.query("mask=='include_ambiguous' and method=='gp'").n.item(),3)
        self.assertEqual(d.query("mask=='uncensored' and method=='gp'").n.item(),1)
        sub=c.query("mask=='clear' and method=='tree' and cut==0.6")
        self.assertEqual(sub.fp.item(),1)
        self.assertEqual(sub.tp.item(),1)

    def test_blocks(self):
        f=pd.DataFrame(dict(n=np.ones(20),tree=1.,gp=0.,never=3.))
        f.loc[3]=np.nan
        rows=list(e.paired(f,np.repeat([2024,2025],10),5))
        self.assertEqual(rows[0]['runs'],3)
        self.assertEqual(rows[0]['matched'],19)
        self.assertEqual(rows[0]['gap'],-2.)
        self.assertEqual(rows[0]['replicates'],2000)
        self.assertEqual(list(e.paired(f,np.repeat([2024,2025],10),10))[0]['replicates'],0)

    def test_gate(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            folder=root/'freeze'
            folder.mkdir()
            (folder/'receipt.json').write_text('{}')
            with patch.object(e,'inventory',side_effect=AssertionError('Read evaluation before freeze')):
                with self.assertRaises(ValueError):e.execute('evaluate',root,root,'0'*64)

if __name__=='__main__':
    with e.threadpool_limits(limits=1):
        unittest.main()
