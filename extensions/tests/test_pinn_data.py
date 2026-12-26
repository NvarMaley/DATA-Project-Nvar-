"""Small invented controls. No reserved designs, model training or new checkpoints."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import pinn_data as p
from spxv2.pde import solve, extract


X = np.array([[.67,.02,.25],[.98,.04,.375],[1.13,.05,.75],[1.36,.12,.50]])


class Controls(unittest.TestCase):
    def test_train_only(self):
        with patch.object(p,'states',side_effect=[X[:2],X[2:]]) as sampler:
            data = p.development(None)
        self.assertEqual([a.args for a in sampler.call_args_list],[('train',),('val',)])
        self.assertEqual(data['train_ood'].shape,(2,9))
        self.assertTrue(data['train_ood'][0,0])
        self.assertEqual(data['train_ood'].sum(),1)
        self.assertFalse(data['val_ood'].any())
        with self.assertRaises(ValueError):
            p.distinct(X,X[:1]+1.e-11)

    def test_stream_matches_chapter_seven(self):
        rows = X.copy()
        rows[0,2] = .75*5.5/16
        for side in 'CP':
            values = p.adi(rows,side,(40,20,16))
            for i,o in enumerate(p.options(rows,side)):
                n = 16*o.t/.75
                expected = []
                for level in (int(np.floor(n)),int(np.ceil(n))):
                    z = p.options(np.array([[o.spot/p.K,o.v0,level*.75/16]]),side)[0]
                    grid = solve(z,40,20,level,damp=True)
                    price,delta = extract(grid,o.spot,p.K,o.v0)
                    expected.append([price/p.K,delta])
                np.testing.assert_allclose(values[:,i],np.average(expected,axis=0,weights=[1-n%1,n%1]),atol=5e-13,rtol=0)

    def test_analytic_delta_and_homogeneity(self):
        model = p.reload_trial(p.MODEL)
        for side in 'CP':
            y,delta = p.neural(X,side,model)
            direct,d = model(p.inputs(X),side)
            np.testing.assert_allclose(y,direct/p.K,atol=1e-13)
            np.testing.assert_allclose(delta,d,atol=1e-12)
            bump = np.array([1e-6,0.,0.])
            fd = (p.neural(X+bump,side,model)[0]-p.neural(X-bump,side,model)[0])/2e-6
            np.testing.assert_allclose(delta,fd,atol=1e-8)

    def test_pairing_units_and_parity(self):
        with patch.object(p,'GRIDS',{'pde':(40,20,16)}):
            out = p.comparisons(X,None)
        for name in ('guarded','scalar'):
            np.testing.assert_array_less(abs(out[name+'_parity']),1e-12)
            np.testing.assert_array_less(abs(out[name+'_delta_parity']),1e-12)
            self.assertTrue(out[name+'_legal'].all())
        for key in ('y','delta','put_y','put_delta'):
            np.testing.assert_allclose(out['scalar_'+key],out['guarded_'+key],atol=1e-8)
        self.assertEqual(out['guarded_flags'].shape,(len(X),2))
        np.testing.assert_array_equal(out['in_support'],[False,True,True,True])

    def test_invalid_reference_and_overwrite_fail_closed(self):
        with patch.object(p.hs,'adaptive',return_value={'warnings':['open_tail']}):
            with self.assertRaises(ArithmeticError):
                p.reference(p.options(X,'C'),None)
        with tempfile.TemporaryDirectory() as folder:
            dst = Path(folder)/'dummy.npz'
            p.save(dst,dict(x=X))
            with self.assertRaises(FileExistsError):
                p.save(dst,dict(x=X[:1]))
            with np.load(dst,allow_pickle=False) as f:
                np.testing.assert_array_equal(f['x'],X)


if __name__ == '__main__':
    unittest.main()
