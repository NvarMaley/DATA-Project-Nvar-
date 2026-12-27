"""Small invented controls for 18c. No study transfer or model fitting."""
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import transfer18c as t


class TransferControls(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(t.filename(29), 'date_29.npz')
        for i in (-1,30,True):
            with self.assertRaises(ValueError):
                t.filename(i)
        ids = t.ids()
        self.assertEqual(len(set(zip(ids['method'],ids['seed']))),57)
        np.testing.assert_array_equal(ids['seed'][7:],np.tile(np.arange(10),5))
        np.testing.assert_array_equal(ids['stream']*10000 + ids['path'],np.arange(30000))

    def test_block_matching(self):
        """One path per block, including an unavailable raw variance state."""
        s = np.full((500,31),2500.)
        s[250,30] += 5
        v = np.full_like(s,.04)
        v[250,2] = -.03
        rows = [{'zero':0},{'zero':1}]
        entry = {'params':[.04,1.,.04,.5,-.6], 'premium':12.}
        def model(x,side):
            self.assertEqual(side,'C')
            self.assertEqual(x.shape,(60,10))
            self.assertEqual(x[32,5],0.)
            return np.zeros(len(x)),np.full(len(x),.5)
        record = t.p.ledger(s,np.full((500,30),.5),12.,2500.,.03,.015)
        reference = np.stack(t.dollars(record))
        self.assertLessEqual(t.check_paths(s,v,entry,rows,reference,model),t.TOL)
        with self.assertRaises(ValueError):
            t.check_paths(s,v,entry,rows,np.roll(reference,250,axis=1),model)
        with self.assertRaises(AssertionError):
            t.check_paths(s,v,entry,rows[::-1],reference,model)

    def test_accounts(self):
        """Synthetic networks reduce exactly to the two static controls."""
        s = 2500. + np.arange(5)[:,None]*np.arange(31)
        scale = np.stack([np.zeros(4),np.ones(4)])
        head = {'head.weight':np.zeros((1,2)), 'head.bias':np.zeros(1)}
        lstm = {**head,'cell.weight_ih':np.zeros((8,7)), 'cell.weight_hh':np.zeros((8,2)),
                'cell.bias_ih':np.zeros(8), 'cell.bias_hh':np.zeros(8)}
        ff = {**head,'head.bias':np.array([np.arctanh(.5)]),
              'first.weight':np.zeros((2,7)),'first.bias':np.zeros(2),
              'second.weight':np.zeros((2,2)),'second.bias':np.zeros(2)}
        loss, fees = t.evaluate(s,12.,[(scale,lstm),(scale,ff)],batch=2)
        np.testing.assert_allclose(loss[[2,3]],loss[[1,0]],rtol=0,atol=1.e-7)
        np.testing.assert_allclose(fees[[2,3]],fees[[1,0]],rtol=0,atol=1.e-7)
        gross = t.p.ledger(s,np.full((5,30),.5),12.,2500.,.03,.015,fee_bps=0.)
        np.testing.assert_allclose(loss[0]-gross['loss'],fees[0],atol=1.e-7)
        np.testing.assert_allclose(fees[0],.005*(s[:,0]*np.exp(.03*30/365)+s[:,-1]))
        np.testing.assert_array_equal(fees[1],0.)

    def test_weight_archive(self):
        old, combined = {}, {}
        for name,width,start in zip(t.ARMS,t.WIDTH,t.FIRST):
            fields = {'scale':np.ones((2,4)), 'head.weight':np.zeros((1,width)),
                      'head.bias':np.zeros(1)}
            if name=='ff_es':
                fields.update({'first.weight':np.zeros((width,7)), 'first.bias':np.zeros(width),
                               'second.weight':np.zeros((width,width)), 'second.bias':np.zeros(width)})
            else:
                fields.update({'cell.weight_ih':np.zeros((4*width,7)), 'cell.weight_hh':np.zeros((4*width,width)),
                               'cell.bias_ih':np.zeros(4*width), 'cell.bias_hh':np.zeros(4*width)})
            for seed in range(10):
                for field,x in fields.items():
                    combined[f'{name}_{seed}_{field}'] = x
                    if seed<3:
                        old[f'{start+seed}_{field}'] = x
        with tempfile.TemporaryDirectory() as folder:
            source, new = Path(folder)/'old.npz', Path(folder)/'new.npz'
            np.savez(source,**old)
            np.savez(new,**combined)
            with patch.object(t,'OLD',source), patch.object(t,'ARCHIVE',t.p.digest(source)):
                self.assertEqual(len(t.read_models(new,t.p.digest(new))),50)
                with self.assertRaises(ValueError):
                    t.read_models(new,'wrong')
                combined['rl_es_1_head.bias'] = np.ones(1)
                np.savez(new,**combined)
                with self.assertRaises(ValueError):
                    t.read_models(new,t.p.digest(new))

    def test_publish(self):
        data = {'loss':np.zeros((2,5))}
        meta = {'output_sha256':t.signature(data)}
        def reject(path):
            raise ValueError('corrupt')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'date_00.npz'
            with self.assertRaises(ValueError):
                t.publish(path,data,meta,reject)
            self.assertFalse(path.exists())
            t.publish(path,data,meta,lambda _:None)
            with self.assertRaises(FileExistsError):
                t.publish(path,data,meta,lambda _:None)
            data['loss'][0,0] = 1
            self.assertNotEqual(meta['output_sha256'],t.signature(data))


if __name__ == '__main__':
    unittest.main()

