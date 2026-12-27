"""No production training or transfer outcomes are used by these checks."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import train18c as t


class TestExtraSeeds(unittest.TestCase):
    def test_frozen_roster(self):
        stamp = t.plan()
        self.assertEqual([k[-1] for k in t.NEW],list(range(3,10))*5)
        self.assertEqual(stamp['chosen']['rl_es'],[21,22,23])
        self.assertEqual(len(set(stamp['torch_seeds'])),10)
        self.assertEqual(t.fields(t.NEW[14])['head.weight'],(1,131))
        with patch.object(t.p,'stream',return_value=np.random.SeedSequence(1)):
            with self.assertRaisesRegex(ValueError,'collision'):
                t.plan()

    def test_original_models(self):
        metadata = json.loads(t.TRAINING.read_text())
        self.assertTrue(all(t.p.digest(path)==h for path,h in t.PINS.items()))
        with np.load(t.ARCHIVE) as archive:
            for arm in t.JOBS:
                if arm[-1]<3:
                    j = t.p.JOBS.index(arm)
                    t.check_meta(metadata[j],arm,j,False)
                    t.network(archive,arm,f'{j}_')

    def fixture(self,j):
        arm = t.NEW[j]
        old = t.p.JOBS.index((*arm[:-1],0))
        meta = json.loads(t.TRAINING.read_text())[old]
        steps = [[i+1,1.,1.,1.] for i in range(400)]
        steps[40][3],steps[120][3] = [r['threshold'] for r in meta['checkpoints'][:2]]
        meta.update(job=j,arm=arm,updates=steps,episodes_checked=100000 if arm[0]=='rl' else 0,
                    source=t.source(),seconds=meta['checkpoints'][-1]['seconds'])
        data = {'scale':np.ones((2,4))}
        for n in t.p.CHECKS:
            for field,shape in t.fields(arm).items():
                if field!='scale':
                    data[f'{n}_{field}'] = np.zeros(shape)
        meta['arrays'] = t.fingerprint(data)
        data['meta'] = json.dumps(meta)
        return data

    def test_worker_identity_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/'00.npz'
            data = self.fixture(0)
            t.p.save(dest,data)
            self.assertEqual(t.verify(dest,0)['arm'][-1],3)
            with self.assertRaises(ValueError):
                t.verify(dest,1)
            with self.assertRaises(FileExistsError):
                t.p.save(dest,data)
            data['100000_head.bias'][0] += 1
            bad = Path(tmp)/'bad.npz'
            t.p.save(bad,data)
            with self.assertRaisesRegex(ValueError,'Changed checkpoint'):
                t.verify(bad,0)

    def test_incomplete_or_wrong_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for j in (-1,35):
                with self.assertRaises(ValueError):
                    t.train(j,out)
            with self.assertRaisesRegex(ValueError,'inventory'):
                t.merge(out)
            self.assertFalse((out/'weights').exists())

    def test_deterministic_initialisation(self):
        import torch
        torch.set_num_threads(1)
        for arm in (t.NEW[0],t.NEW[14],t.NEW[21]):
            kind,_,w,k = arm
            one = t.p.model_for(kind,w,k).state_dict()
            two = t.p.model_for(kind,w,k).state_dict()
            three = t.p.model_for(kind,w,k+1).state_dict()
            for field,value in one.items():
                self.assertEqual(tuple(value.shape),t.fields(arm)[field])
                self.assertTrue(torch.equal(value,two[field]))
            self.assertFalse(torch.equal(one['head.weight'],three['head.weight']))


if __name__=='__main__':
    unittest.main()
