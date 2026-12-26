"""ANN02 controls on invented prices and analytic claims only. OpenAI Codex assisted."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import regime_train as r
try:
    import torch
except ImportError:
    torch = None


class LawControls(unittest.TestCase):
    def test_input_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            f = Path(directory)/'dummy.npz'
            info = r.law(1)
            xy = dict(train_x=np.zeros((2,3)), val_x=np.ones((1,3)),
                      train_y=np.zeros(2), val_y=np.zeros(1),
                      train_law_index=1, train_law_params=info['law_params'])
            np.savez(f, **xy)
            with self.assertRaisesRegex(ValueError, 'sample size'):
                r.check_input(f, info)
            with self.assertRaisesRegex(ValueError, 'identity'):
                r.check_input(f, r.law(2))
            np.savez(f, **dict(xy, train_law_params=r.law(8)['law_params']))
            with self.assertRaisesRegex(ValueError, 'identity'):
                r.check_input(f, info)
            np.savez(f, **xy, test_x=np.zeros(1))
            with self.assertRaisesRegex(ValueError, 'development'):
                r.check_input(f, info)
            with patch.object(r, 'GATE', f), self.assertRaisesRegex(ValueError, 'roster'):
                r.law(0)
            with patch.object(r, 'TRAINER', f), self.assertRaisesRegex(ValueError, 'ANN01'):
                r.configured(0)
        for index in (-1,30):
            with self.assertRaises(ValueError):
                r.law(index)
        for j,t in [(-1,1),(15,1),(3,2)]:
            with self.assertRaises(ValueError):
                r.train(0,j,t,'unused','unused')

    @unittest.skipUnless(torch is not None, 'Requires the optional PyTorch environment')
    def test_exact_stock_variance_claim_and_zero_face(self):
        import pinn_train as original
        gate = json.loads(r.GATE.read_bytes())
        z = torch.tensor([[1.,0.,.1],[1.2,.07,.35],[.9,.5,.5]],dtype=torch.float64)
        first, _ = r.configured(0)
        for i in range(30):
            row = gate['dates'][i]
            _, k, theta, xi, rho = row['params']
            model, info = r.configured(i)
            self.assertEqual(row['date'], info['law_date'])
            self.assertEqual((model.KAPPA,model.THETA,model.XI,model.RHO),(k,theta,xi,rho))
            self.assertEqual((model.K,model.R,model.Q),(100.,.03,.015))
            self.assertEqual(model.SEEDS,(571201,571202,571203))

            # The discounted claim x*v has cross variation rho*xi*x*v.
            def exact(points):
                x,v,t = points.unbind(1)
                speed = k-rho*xi
                b = torch.exp(-speed*t)
                return x*torch.exp(-.015*t)*(v*b+k*theta*(1-b)/speed)

            np.testing.assert_allclose(model.residual(exact,z).detach(),0.,atol=2e-12)
            np.testing.assert_allclose(model.residual(lambda p:p[:,1], z[:1]).detach(),
                                       -k*theta,atol=1e-12)
        self.assertEqual(first.KAPPA,gate['dates'][0]['params'][1])
        self.assertEqual((original.KAPPA,original.THETA,original.XI,original.RHO),(2.,.04,.3,-.7))

    @unittest.skipUnless(torch is not None, 'Requires the optional PyTorch environment')
    def test_toy_checkpoint_roundtrip(self):
        import pinn_train as original
        self.assertEqual((r.STEPS,r.COUNTS),(2000,(16384,2048)))
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            root = Path(d)
            data, out = root/'train.npz', root/'jobs/13.npz'
            z = np.random.default_rng(8).uniform(size=(40,3))*[4.,.5,1.]
            y = np.maximum(z[:,0]-1,0)
            info = r.law(29)
            np.savez(data, train_x=z[:32],train_y=y[:32],val_x=z[32:],val_y=y[32:],
                     train_law_index=29,train_law_params=info['law_params'])
            with patch.object(r,'STEPS',1),patch.object(r,'COUNTS',(32,8)):
                meta = r.train(29,13,1,data,out)
            for key, value in info.items():
                self.assertEqual(meta[key],value)
            self.assertEqual((meta['arm'],meta['seed'],meta['weight']),('pde1',571203,1.))
            self.assertEqual(meta['data_sha256'],r.digest(data))
            self.assertEqual(meta['source_sha256'],r.TRAINER_SHA)
            with np.load(out,allow_pickle=False) as a:
                self.assertEqual(json.loads(a['meta'].item()),meta)
                self.assertEqual(tuple(a['columns']),original.COLUMNS)
                self.assertEqual(a['history'].shape,(1,len(original.COLUMNS)))
            pred = original.load_model(out)(torch.tensor(z[32:],dtype=torch.float32))
            mse = (pred.double()-torch.tensor(y[32:],dtype=torch.float32)).square().mean().item()
            self.assertAlmostEqual(mse,meta['best_val_mse'],places=11)
            with self.assertRaises(FileExistsError):
                r.train(29,13,1,data,out)


if __name__ == '__main__':
    unittest.main()
