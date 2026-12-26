"""Small H05 and H07 probes. Run with PYTHONPATH=src under the training Python."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import torch
import policies18 as p


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.s=p.K*np.exp(np.arange(31)[None,:]*np.array([.002,-.003,.0007])[:,None])
        self.scale=p.scaler(self.s)
        self.net=p.model_for('lstm',32,0)
        self.weights={k:v.detach().numpy() for k,v in self.net.state_dict().items()}

    def run_policy(self,s):
        return p.replay(s,25.,self.scale,self.weights)[1]

    def test_causal(self):
        baseline=self.run_policy(self.s)
        for s in (self.s.copy(),np.pad(self.s,((0,0),(0,7)))):
            s[:,15:]*=1.1
            np.testing.assert_allclose(self.run_policy(s)[:,:15],baseline[:,:15],atol=1e-12)
        np.testing.assert_allclose(self.run_policy(self.s[::-1]),baseline[::-1],atol=1e-12)
        np.testing.assert_allclose(self.run_policy(self.s[:1]),baseline[:1],atol=1e-12)
        np.testing.assert_allclose(self.run_policy(np.pad(self.s,((0,0),(0,7)))),baseline,atol=1e-12)
        raw,pos,_=p.replay(self.s,25.,self.scale,self.weights,delay=True)
        np.testing.assert_array_equal(pos[:,0],0)
        np.testing.assert_allclose(pos[:,1:],np.tanh(raw[:,:-1]))
        self.assertTrue((abs(pos)<=1).all() and (abs(np.diff(pos))<=2).all())

    def test_cash(self):
        for h in (0.,.5):
            for fee in (0.,1.):
                weights={k:np.zeros_like(v) for k,v in self.weights.items()}
                weights['head.bias'][:]=np.arctanh(h)
                _,_,account=p.replay(self.s,25.,self.scale,weights,fee)
                terminal=((25.-p.K*h*(1+fee/10000))*p.FUND**30+
                          h*p.Q/365*(self.s[:,:30]@(p.FUND**np.arange(29,-1,-1)))+
                          h*self.s[:,30]*(1-fee/10000)-np.maximum(0.,self.s[:,30]-p.K))
                np.testing.assert_allclose(-100*terminal,account['loss'],atol=1e-6,rtol=0)

    def test_direct_gradient(self):
        x=torch.from_numpy((p.features(self.s)-self.scale[0])/self.scale[1])
        for kind in ('ff','lstm'):
            net=p.model_for(kind,32,0)
            def loss():
                return (p.rollout(net,torch.from_numpy(self.s),x,25.)[0]/10000).square().mean()
            loss().backward()
            b=net.head.bias
            with torch.no_grad():
                b.add_(1e-6)
                high=loss()
                b.sub_(2e-6)
                low=loss()
            self.assertAlmostEqual(float((high-low)/2e-6),float(b.grad),places=5)

    def test_score(self):
        mu=torch.tensor(0.2,dtype=torch.double,requires_grad=True)
        u=torch.tensor(.3,dtype=torch.double)
        score=p.log_density(mu,u)
        score.backward()
        diff=(p.log_density(mu+1e-5,u)-p.log_density(mu-1e-5,u))/2e-5
        self.assertAlmostEqual(float(diff.detach()),float(mu.grad),places=7)
        # Bernoulli score E[(C-b) grad log P] is invariant to a constant baseline.
        for b in (-3.,0.,4.):
            self.assertAlmostEqual(.4*(1-b)/.4-.6*(2-b)/.6,-1.)
        np.testing.assert_allclose(p.centered(np.array([1.,3.,8.])),[-4.5,-1.5,6.])
        s=torch.from_numpy(self.s)
        x=torch.from_numpy((p.features(self.s)-self.scale[0])/self.scale[1])
        y,raw,score=p.rollout(self.net,s,x,25.,torch.ones_like(s[:,:30]))
        self.assertFalse(y.requires_grad or raw.requires_grad)
        self.assertTrue(score.requires_grad)
        p.check(self.s,torch.tanh(raw).numpy(),25.,1.,y.numpy())

    def test_rl_update(self):
        s=torch.from_numpy(self.s)
        x=torch.from_numpy((p.features(self.s)-self.scale[0])/self.scale[1])
        for objective in ('es','mse'):
            net=p.model_for('rl',32,0)
            z=torch.tensor(0.,dtype=torch.double,requires_grad=objective=='es')
            before=net.head.weight.detach().clone()
            adam=torch.optim.Adam([{'params':net.parameters(),'lr':.003},
                                   {'params':[z],'lr':.012}])
            noise=torch.from_numpy(np.random.default_rng(p.stream(3,0,0)).standard_normal((3,30)))
            loss,u,logp=p.rollout(net,s,x,25.,noise)
            cost=z+20*(loss/10000-z).relu() if objective=='es' else (loss/10000)**2
            target=cost.mean()+(p.centered(cost.detach())*logp).mean()
            target.backward()
            self.assertTrue(all(torch.isfinite(v.grad).all() for v in net.parameters()))
            self.assertGreater(float(net.cell.weight_hh.grad.norm()),0)
            self.assertEqual(z.grad is not None,objective=='es')
            torch.nn.utils.clip_grad_norm_([*net.parameters(),z],5,error_if_nonfinite=True)
            adam.step()
            self.assertFalse(torch.equal(before,net.head.weight.detach()))

    def test_streams(self):
        keys=[p.stream(0,i) for i in range(10)]+[p.stream(1,0)]
        keys+=[p.stream(2,i) for i in range(3)]+[p.stream(3,i,j) for i in range(3) for j in range(400)]
        self.assertEqual(len(keys),len({s.generate_state(4).tobytes() for s in keys}))
        self.assertEqual(len(set(p.JOBS)),30)


if __name__=='__main__':
    unittest.main()
