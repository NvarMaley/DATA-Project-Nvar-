"""Synthetic ANN02 controls. No pricing or training. OpenAI Codex assisted."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import regime_eval as ev


class RegimeChecks(unittest.TestCase):
    def test_operator_random_laws_and_zero_variance(self):
        x=np.array([[.71,.05,.17],[1.2,.0,.3],[.98,.5,.45]])
        layers=[(np.array([[.5],[-.11],[.14]]),np.array([.2])),
                (np.array([[1.3]]),np.array([-.06]))]
        h=1.e-4
        a,b,c=np.eye(3)*h
        def f(z):
            return 1.3*np.tanh((z*[.5,4.,2.]-1)@layers[0][0][:,0]+.2)-.06
        dx,dv,dt=[(f(x+k)-f(x-k))/(2*h) for k in (a,b,c)]
        xx,vv=[(f(x+k)-2*f(x)+f(x-k))/h**2 for k in (a,b)]
        xv=(f(x+a+b)-f(x+a-b)-f(x-a+b)+f(x-a-b))/(4*h*h)
        s,v,_=x.T
        for params in ((.2,.04,.02,.9),(3.2,.13,1.24,-.45)):
            ev2=ev.evaluator(params)
            k,t,xi,rho=params
            y,d,res=ev2.forward(layers,x,2)
            approx=dt+.03*f(x)-.015*s*dx-k*(t-v)*dv-.5*v*(s*s*xx+2*rho*xi*s*xv+xi*xi*vv)
            np.testing.assert_allclose(y,f(x))
            np.testing.assert_allclose(d,dx)
            np.testing.assert_allclose(res,approx,atol=8e-8)
            self.assertFalse(np.allclose(res,ev.ann.forward(layers,x,2)[2]))

    def test_diagnostic_faces_and_new_streams(self):
        x=ev.grids()
        self.assertEqual(x['interior'].shape,(4096,3))
        self.assertFalse(np.array_equal(x['interior'],ev.ann.checks_grid()['interior']))
        for face,col,val in [('payoff',2,0),('zero',1,0),('upper',1,.5),('left',0,0),('right',0,4)]:
            self.assertEqual(x[face].shape,(1024,3))
            np.testing.assert_array_equal(x[face][:,col],val)

    def test_archive_identity(self):
        law={'law_index':2,'law_params':[1,.1,.4,-.6]}
        for prefix in ('train_',''):
            z={prefix+k:np.asarray(v) for k,v in law.items()}
            ev.law_inputs(z,law,prefix)
            with self.assertRaisesRegex(ValueError,'Law index'):
                ev.law_inputs(z,dict(law,law_index=21),prefix)
            with self.assertRaises(AssertionError):
                ev.law_inputs(z,dict(law,law_params=[.04,1,.1,.4]),prefix)

    def test_global_seal_and_foreign_job_change(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            dates=[]
            train={}
            for i in ev.INDICES:
                dates.append(dict(date='synthetic-'+i,group=int(i)%3,params=[.1,1,.2,.4,-.6]))
                folder=root/i
                (folder/'jobs').mkdir(parents=True)
                (folder/'train.npz').write_bytes(b'train')
                train[i]=ev.sha(folder/'train.npz')
                for j in ev.JOBS:
                    (folder/'jobs'/j).write_bytes((i+j).encode())
            doc=dict(train=train,pins={'scripts/pinn_train.py':'p','scripts/regime_train.py':'r'})
            with patch.object(ev,'design',return_value=('key',doc,dates)), \
                 patch.object(ev,'configured',side_effect=lambda law:nullcontext()), \
                 patch.object(ev,'development') as check:
                check.side_effect=ValueError('invalid validation')
                with self.assertRaisesRegex(ValueError,'invalid validation'):
                    ev.freeze(root)
                self.assertFalse((root/'freeze.json').exists())
                check.reset_mock()
                check.side_effect=None
                seal=ev.freeze(root)
                self.assertEqual(check.call_count,30)
                self.assertEqual(sum(len(d['jobs']) for d in seal['laws'].values()),450)
                self.assertEqual(ev.require_freeze(root),seal)
                (root/'29/jobs/14.npz').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'global freeze'):
                    ev.review(root,0)
                (root/'29/jobs/14.npz').unlink()
                with self.assertRaisesRegex(ValueError,'15 jobs'):
                    ev.require_freeze(root)

    def test_incomplete_scores_do_not_publish(self):
        fake=type('Fake',(),{'evaluated':lambda *a:({'common':np.arange(1024)>0},None,None)})
        with patch.object(ev,'configured',return_value=nullcontext()), \
             patch.object(ev,'development',return_value=({},[])), \
             patch.object(ev,'law_inputs'), patch.object(ev,'load',return_value={}), \
             patch.object(ev,'evaluator',return_value=fake):
            with self.assertRaisesRegex(ValueError,'Incomplete'):
                ev.compute(Path('.'),{'law_params':[1,.2,.4,-.6]},False)


if __name__=='__main__':
    unittest.main()
