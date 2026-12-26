"""Small independent finite difference checks. OpenAI Codex assisted."""
import unittest
from dataclasses import replace
import numpy as np
from spxv2.heston_cases import fixtures
from spxv2.heston_scalar import deterministic
from spxv2.pde import operators, solve, extract
from spxv2.pde_audit import verify, saved


class PDE(unittest.TestCase):
    def test_stencils(self):
        o=fixtures()[6]
        x,v,mixed,spot,variance=operators(o,40,20,1.)
        xy=np.outer(v,x).ravel()
        dxv=(mixed@xy).reshape(len(v),len(x))[:,1:-1]
        np.testing.assert_allclose(dxv,np.broadcast_to(o.rho*o.xi*v[:,None],dxv.shape),atol=1e-12)
        np.testing.assert_allclose((variance@xy)[1:len(x)-1],o.kappa*o.theta*x[1:-1],atol=1e-12)
        np.testing.assert_allclose((spot@np.ones_like(xy))[1:len(x)-1],-o.r,atol=1e-12)

    def test_constant(self):
        o=replace(fixtures()[6],xi=0.)
        price,delta=deterministic(o)
        grid=solve(o,160,40,40)
        px,dt=extract(grid,o.spot,o.strike,o.v0)
        self.assertLess(abs(px-price),.3)
        self.assertLess(abs(dt-delta),.001)
        with self.assertRaises(ValueError):
            extract(grid,4*o.strike,o.strike,o.v0)

    def test_evidence(self):
        frames=verify(saved())
        with self.assertRaises(ValueError):
            verify((frames[0].iloc[:-1],*frames[1:]))
