"""Deterministic unit controls for 12. OpenAI Codex assisted."""
from pathlib import Path
import unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from gp_core import GP, kernel, improvement
from gp12 import Emulator, Small, fd_error, grids, parity, calibration, select


class GPChecks(unittest.TestCase):
    def test_kernel_and_hand_posterior(self):
        # Two equal labels. Two observations of the same latent state lead to a scalar update.
        for kind in ('m52','rbf'):
            x=np.zeros((2,1))
            m=GP(x,np.ones(2),kind,theta=np.array([0.,0.,np.log(.5)]),
                 optimise=False,constant=False,fixed_inputs=True)
            # Explicit scale for the constant, otherwise near-zero variance fixture.
            mean,sd=m.predict(x)
            self.assertAlmostEqual(mean[0],2/2.25,8)
            self.assertAlmostEqual((sd[0]/m.yscale)**2,.25/2.25,8)
            self.assertAlmostEqual(kernel(x,x,m.theta,kind)[0][0,1],1.)

    def test_likelihood_gradient(self):
        rng=np.random.default_rng(515)
        x=rng.normal(size=(12,3))
        y=rng.normal(size=12)
        for kind in ('m52','rbf'):
            m=GP(x,y,kind,optimise=False)
            t=np.array([.2,-.3,.1,.2,-2.])
            grad=m.nll(t)[1]
            fd=np.array([(m.nll(t+e)[0]-m.nll(t-e)[0])/2e-5 for e in 1e-5*np.eye(len(t))])
            np.testing.assert_allclose(grad,fd,rtol=1e-5,atol=1e-5)

    def test_derivative_and_parity(self):
        x,z,regions=grids(.5)
        self.assertEqual((len(x),len(z)),(900,3200))
        self.assertEqual((regions=='aligned_seen').sum(),4)
        x=x[::31]
        p=x[:,0]*.25+.01*x[:,5]
        for model in (Small(x,p),Emulator(x,p,'analytic_m52'),Emulator(x,p,'constant_rbf')):
            obs=z[::170]
            self.assertLess(fd_error(model,obs),2e-4)
            a,sd=model.predict(obs)
            np.testing.assert_allclose(a[:,0]-a[:,1],parity(obs),atol=1e-10)
            if sd is not None:
                self.assertTrue((sd>0).all())

    def test_sampling(self):
        s={'group':np.repeat(np.arange(64),16),'pair':np.arange(1024),'valid':np.ones((1024,2),bool)}
        ids=select(s,32)
        np.testing.assert_array_equal(ids,select(s,64)[:32])
        np.testing.assert_array_equal(ids%16,np.arange(32)%16)
        self.assertEqual(len(np.unique(s['group'][ids])),32)

    def test_metrics(self):
        y=np.array([0.,2.])
        r=calibration(y,np.zeros(2),np.ones(2))
        self.assertAlmostEqual(r['coverage95'],.5)
        self.assertAlmostEqual(r['mae'],1.)
        self.assertAlmostEqual(r['nll'],.5*np.log(2*np.pi)+1)
        np.testing.assert_allclose(improvement(1,np.array([.5,2.,1.]),[0.,0.,1.]),
                                   [.5,0.,1/np.sqrt(2*np.pi)])


if __name__=='__main__':
    unittest.main()
