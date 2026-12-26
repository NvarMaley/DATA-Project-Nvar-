"""Regression for full-truncation hedge states. Codex assisted."""
import unittest
import numpy as np
from spxv2.mlp_design import anchor


class ZeroVariance(unittest.TestCase):
    def test_limit(self):
        x = np.tile([100.,100.,.5,.0,.0,0.,2.,.04,.3,-.7],(3,1))
        x[:,0] = [90.,100.,110.]
        with np.errstate(all='raise'):
            calls, call_delta = anchor(x,'C')
            puts, put_delta = anchor(x,'P')
        np.testing.assert_allclose(calls,[0.,0.,10.])
        np.testing.assert_allclose(puts,[10.,0.,0.])
        np.testing.assert_allclose(call_delta,[0.,.5,1.])
        np.testing.assert_allclose(call_delta-put_delta,1.)
        x[:,5] = -.001
        with self.assertRaises(ValueError):
            anchor(x,'C')
