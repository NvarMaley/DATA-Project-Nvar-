"""Synthetic controls only. Never touch any actual training or evaluation sets."""
import contextlib
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
    import pinn_train as p


@unittest.skipUnless(torch is not None, 'Requires the optional PyTorch environment')
class PINNControls(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(83)

    def test_exact_discounted_claims(self):
        # Terminal claims 1, x and x*v. In the last case, under the stock
        # numeraire, the linear coefficient decays with kappa - rho*xi.
        points = torch.tensor([[1., 0., .3], [3., .2, .6], [2., .5, .95]], dtype=torch.float64)

        def cross(z):
            x, v, t = z.unbind(1)
            speed = 2.21
            b = torch.exp(-speed*t)
            return x*torch.exp(-.015*t)*(b*v + .08*(1-b)/speed)

        for solution in (lambda z: torch.exp(-.03*z[:, 2]),
                         lambda z: z[:, 0]*torch.exp(-.015*z[:, 2]), cross):
            np.testing.assert_allclose(p.residual(solution, points).detach(), 0., atol=1e-12)

    def test_variance_zero_is_not_absorbing(self):
        z = torch.tensor([[1., 0., .1], [1.2, 0., .5]], dtype=torch.float64)
        np.testing.assert_allclose(p.residual(lambda a: a[:, 1], z).detach(), -.08, atol=1e-13)
        np.testing.assert_allclose(p.residual(lambda a: a[:, 2], z).detach(),
                                   1+.03*z[:, 2].numpy(), atol=1e-13)

    def test_finite_difference_in_physical_coordinates(self):
        model = p.Call().double()
        z = torch.tensor([[1., .04, .1], [1.7, .35, .7]], dtype=torch.float64)
        x, v, _ = z.unbind(1)
        h = 1.e-4
        a, b, c = torch.eye(3, dtype=z.dtype)*h
        with torch.no_grad():
            y = model(z)
            fx, fv, ft = [(model(z+d)-model(z-d))/(2*h) for d in (a,b,c)]
            xx, vv = [(model(z+d)+model(z-d)-2*y)/h**2 for d in (a,b)]
            xv = (model(z+a+b)-model(z+a-b)-model(z-a+b)+model(z-a-b))/(4*h*h)
            check = (ft + .03*y - .015*x*fx - (.08-2*v)*fv - .5*x*x*v*xx
                     + .21*x*v*xv - .045*v*vv)
        np.testing.assert_allclose(p.residual(model,z).detach(), check, atol=3e-8)

    def test_ablation_and_paired_sampling(self):
        x, y = torch.rand(100, 3), torch.rand(100)
        net = p.Call()
        results = []
        for arm in range(5):
            streams = [torch.Generator().manual_seed(812+i) for i in range(4)]
            before = streams[3].get_state()
            parts, terms, total = p._terms(net, x, y, arm, streams)
            self.assertEqual('pde' in terms, arm >= 2)
            self.assertEqual('terminal' in terms, arm > 0)
            self.assertEqual(torch.equal(before, streams[3].get_state()), arm < 2)
            results.append({k:v.item() for k,v in parts.items()})
            self.assertAlmostEqual(total.item(),sum(v.item()*(p.WEIGHTS[arm] if k=='pde' else 1.)
                                                    for k,v in terms.items()),delta=1.e-5)
            del total, terms, parts
        for row in results:
            for k,v in row.items():
                self.assertEqual(v,results[-1][k])

    def test_save_and_replay(self):
        with tempfile.TemporaryDirectory() as wd, contextlib.redirect_stdout(StringIO()):
            z = np.random.default_rng(729).uniform(size=(70,3))*[4., .5, 1.]
            y = np.maximum(0.,z[:,0]-1)
            data, out = Path(wd)/'train.npz', Path(wd)/'model.npz'
            np.savez(data, train_x=z[:60], train_y=y[:60], val_x=z[60:], val_y=y[60:],
                     meta="synthetic", train_delta=y[:60], val_ood=y[60:])
            with patch.dict(p.BATCHES, supervised=32, boundary=32, terminal=32, interior=64):
                meta = p.train(14, data, 26, out, 1)
            self.assertEqual((meta['weight'],meta['seed']), (10.,571203))
            with np.load(out, allow_pickle=False) as archive:
                self.assertEqual(json.loads(archive['meta'].item()),meta)
                hist = dict(zip(archive['columns'],archive['history'].T))
                self.assertTrue(np.all(hist['grad_norm']>0))
                self.assertTrue(np.isfinite(hist['grad_pde'][-2:]).all())
                self.assertEqual(meta['best_step'],1+np.nanargmin(hist['val_mse']))
            model = p.load_model(out)
            pred = model(torch.tensor(z[60:],dtype=torch.float32)).detach().double()
            self.assertAlmostEqual((pred-torch.tensor(y[60:]).float()).square().mean().item(),
                                   meta['best_val_mse'],places=11)
            with self.assertRaises(FileExistsError):
                p.train(14,data,1,out,1)

    def test_data_isolation(self):
        with tempfile.TemporaryDirectory() as wd:
            file = Path(wd)/'train.npz'
            x,y = np.zeros((2,3)),np.zeros(2)
            np.savez(file,train_x=x,train_y=y,val_x=x,val_y=y)
            with self.assertRaisesRegex(ValueError,'overlap'):
                p._dataset(file.read_bytes())
            np.savez(file,train_x=x,train_y=y,val_x=x,val_y=y,test_y=y)
            with self.assertRaisesRegex(ValueError,'Only training'):
                p._dataset(file.read_bytes())


if __name__=='__main__':
    unittest.main()
