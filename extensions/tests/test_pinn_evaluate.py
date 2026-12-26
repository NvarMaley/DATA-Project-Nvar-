"""Invented surfaces and fake archive identities only. OpenAI Codex assisted."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import pinn_evaluate as ev


class EvaluationControls(unittest.TestCase):
    def test_value_delta_and_full_operator(self):
        # One hidden unit with nonzero dependence on all three physical coordinates.
        x=np.array([[1.1,.07,.42],[.95,.0,.2],[1.5,.5,.3]])
        w=np.array([[.6],[-.11],[.12]])
        layers=[(w,np.array([.4])),(np.array([[1.7]]),np.array([-.12]))]
        y,delta,residual=ev.forward(layers,x,2)
        q=np.tanh((x*[.5,4.,2.]-1)@w[:,0]+.4)
        np.testing.assert_allclose(y,1.7*q-.12)
        np.testing.assert_allclose(delta,.51*(1-q*q))
        h=1.e-4
        a,b,c=np.eye(3)*h
        def f(z):
            return ev.forward(layers,z,0)
        dx,dv,dt=[(f(x+k)-f(x-k))/(2*h) for k in (a,b,c)]
        xx,vv=[(f(x+k)-2*y+f(x-k))/h**2 for k in (a,b)]
        xv=(f(x+a+b)-f(x+a-b)-f(x-a+b)+f(x-a-b))/(4*h*h)
        s,v,_=x.T
        numeric=dt+.03*y-.015*s*dx-(.08-2*v)*dv-.5*v*(s*s*xx-.42*s*xv+.09*vv)
        np.testing.assert_allclose(residual,numeric,atol=6e-8,rtol=1e-7)

    def test_common_support_units_and_primary_sign(self):
        x=np.array([[1.,.03,.1],[.68,.04,.2],[1.1,.07,.5]])
        ood=np.zeros((3,9),bool)
        ood[1,0]=True
        rows=[]
        for name in ev.METHODS:
            price=np.full(3,.01 if name=='job01' else .02)
            delta=np.full(3,.3)
            if name=='job03':
                delta+=.05
            if name=='pde_mid':
                price[2]=np.nan
            rows.append(ev.fields(x,price,delta))
        panel=ev.pack(x,ood,ev.METHODS,rows)
        np.testing.assert_array_equal(panel['common'],[True,True,False])
        np.testing.assert_allclose(panel['parity'][:2],0.,atol=1e-15)
        scores=ev.scores(panel)
        primary=scores['contrasts'].query("comparison=='primary' and seed==571201 and subset=='all'")
        self.assertEqual(len(primary),2)
        np.testing.assert_allclose(primary.price_gap,-1.)
        np.testing.assert_allclose(primary.delta_gap,.05)
        self.assertTrue(primary.n.eq(2).all())
        out=scores['metrics'].query("subset=='out_of_support'")
        self.assertTrue(out.n.eq(1).all())
        cov=scores['coverage'].query("method=='pde_mid' and subset=='all'").iloc[0]
        self.assertEqual((cov.scheduled,cov.finite,cov.common),(3,2,2))
        # Keep even a clearly illegal, but finite, call in the support mask.
        illegal=ev.fields(x,np.full(3,-1.),np.full(3,2.))
        self.assertFalse(illegal['legal'].any())
        self.assertTrue(illegal['valid'].all())

    def test_empty_mask_has_no_estimate(self):
        x=np.array([[.9,.04,.3]])
        row=ev.fields(x,np.array([.1]),np.array([.5]))
        panel=ev.pack(x,np.zeros((1,9),bool),ev.METHODS,[row]*len(ev.METHODS))
        summary=ev.scores(panel)['contrasts'].query("subset=='out_of_support'")
        self.assertTrue(summary.n.eq(0).all() and summary.price_gap.isna().all())

    def test_gate_refuses_altered_file_before_test_open(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/'jobs').mkdir()
            (p/'train.npz').write_bytes(b'training only')
            files={}
            for i in range(15):
                f=p/'jobs'/f'{i:02d}.npz'
                f.write_bytes(str(i).encode())
                files[f.name]=ev.sha(f)
            doc=dict(train_sha256=ev.sha(p/'train.npz'),jobs=files,
                     source_sha256=ev.sha(ev.HERE/'pinn_train.py'))
            (p/'freeze.json').write_text(json.dumps(doc))
            self.assertEqual(ev.frozen(p),doc)
            (p/'jobs/13.npz').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Changed job'):
                ev.review(p)

    def test_checkpoint_requires_first_validation_minimum(self):
        doc={'train_sha256':'fixture','source_sha256':'model'}
        meta=dict(job=0,arm='data',weight=0.,seed=571201,steps=2000,train_count=16384,
                  val_count=2048,batches=ev.BATCHES,data_sha256='fixture',source_sha256='model',
                  threads=1,seconds=5.,cpu_seconds=4.,peak_rss_mib=300.,best_step=25,best_val_mse=.1)
        steps=np.arange(1,2001)
        log=dict(step=steps,lr=1e-5+.000495*(1+np.cos(np.pi*(steps-1)/1999)),
                 data=np.ones(2000),total=np.ones(2000),grad_norm=np.ones(2000),
                 seconds=steps/400.,val_mse=np.where(steps%25==0,.1,np.nan),
                 grad_data=np.where(steps%25==0,.01,np.nan))
        z=dict(meta=np.array(json.dumps(meta)),columns=np.array(list(log)),history=np.stack(list(log.values())).T)
        for j,(a,b) in enumerate([(3,128)]+[(128,128)]*3+[(128,1)]):
            z[f'net.{2*j}.weight']=np.zeros((b,a),np.float32)
            z[f'net.{2*j}.bias']=np.zeros(b,np.float32)
        self.assertEqual(ev.checkpoint(z,0,doc)[0]['best_step'],25)
        z['meta']=np.array(json.dumps(dict(meta,best_step=50)))
        with self.assertRaisesRegex(ValueError,'first minimum'):
            ev.checkpoint(z,0,doc)


if __name__=='__main__':
    unittest.main()
