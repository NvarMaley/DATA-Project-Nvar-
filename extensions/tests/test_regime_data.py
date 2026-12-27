"""Invented states only, including difficult laws. No reserved generation."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import regime_data as rd

p = rd.data
X = np.array([[.65,.01,30/365],[.67,.16,.75],[1.,.04,.3],[1.4,.16,.75]])


class LawControls(unittest.TestCase):
    def setUp(self):
        self.params, self.design = p.PARAMS, p.DESIGN

    def tearDown(self):
        p.PARAMS, p.DESIGN = self.params, self.design

    def test_law_and_common_development_design(self):
        roster = json.loads(rd.GATE.read_text())['dates']
        for i,row in enumerate(roster):
            self.assertEqual(rd.configure(i),row)
            self.assertEqual(p.PARAMS,tuple(row['params'][1:]))
            self.assertEqual(p.DESIGN,dict(train=(582011,14),val=(582012,11),test=(582013,10)))
            np.testing.assert_array_equal(p.inputs(X)[:,5],X[:,1])
            self.assertEqual((p.K,p.R,p.Q),(100.,.03,.015))
        for i in (True,-1,30,2.0):
            with self.assertRaises(ValueError):
                rd.configure(i)
        with patch.object(rd,'GATE_SHA','changed'):
            with self.assertRaises(ValueError):
                rd.configure(1)

    def test_only_development_in_file(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp)/'04/train.npz'
            with patch.object(p,'compiler',return_value=None), patch.object(
                    p,'states',side_effect=[X[:2],X[2:]]) as sampler:
                rd.generate(4,path)
            self.assertEqual([a.args for a in sampler.call_args_list],[('train',),('val',)])
            with np.load(path,allow_pickle=False) as z:
                self.assertTrue(all(k.startswith(('train_','val_')) for k in z.files))
                self.assertEqual(z['train_law_index'].item(),4)
                np.testing.assert_array_equal(z['train_law_params'],p.PARAMS)
                self.assertTrue(np.isfinite(z['train_y']).all())
            with self.assertRaises(FileExistsError):
                rd.generate(4,path)
            with self.assertRaises(ValueError):
                rd.generate(5,path)

    def test_refined_panel_cost_and_rejection(self):
        def mock(fn,a,b,**kwargs):
            if b-a>1:
                return 0.,1.,dict(neval=3),'warning'
            return (b*b-a*a)/2,1e-16,dict(neval=3)
        stats = [0,0]
        result = rd.panel(mock,None,0.,2.,stats,epsabs=2e-14,epsrel=2e-14)
        self.assertEqual(result[0],2.)
        self.assertEqual(result[2]['neval'],21)
        self.assertEqual(stats,[1,1])
        with self.assertRaises(ArithmeticError):
            rd.panel(lambda *a:(1.,1.,dict(neval=1),'warning'),None,0.,1.,[0,0])
        with self.assertRaises(ArithmeticError):
            rd.panel(lambda *a:(np.nan,0.,dict(neval=1)),None,0.,1.,[0,0])

    def test_guarded_and_classical_on_hard_laws(self):
        original = p.hs.quad
        for i in (4,18,22):
            rd.configure(i)
            with rd.refinement():
                opts = p.options(X,'C')
                values = p.reference(opts,None)
                fast,_,_ = p.guarded(opts,None)
                self.assertTrue(all(row['valid'] for row in fast))
                np.testing.assert_allclose(values[0],[row['price']/100 for row in fast],atol=1e-6)
                np.testing.assert_allclose(values[1],[row['delta'] for row in fast],atol=1e-6)
                self.assertTrue(np.isfinite(p.adi(X,'C',p.GRIDS['pde_coarse'])).all())
            self.assertIs(p.hs.quad,original)

    def test_freeze_failure_precedes_any_reserved_read(self):
        gate = Mock()
        gate.require_freeze.side_effect = ValueError('unsealed')
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,regime_eval=gate), \
                patch.object(p,'reserved') as reserved, patch.object(p,'compiler') as compiler:
            with self.assertRaisesRegex(ValueError,'unsealed'):
                rd.generate(2,Path(tmp)/'02/test.npz',True)
            gate.require_freeze.assert_called_once_with(Path(tmp))
            reserved.assert_not_called()
            compiler.assert_not_called()


if __name__=='__main__':
    unittest.main()
