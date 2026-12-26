"""Synthetic fixtures for the stage 14 gate and paired statistics. Codex assisted."""
from datetime import datetime, timedelta, timezone
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch
import numpy as np

spec = spec_from_file_location('evaluate14', Path(__file__).resolve().parents[1]/'scripts/evaluate14.py')
adapter = module_from_spec(spec)
spec.loader.exec_module(adapter)


def fixture():
    n = 8
    x = np.tile([2500., 2500., .25, 0., 0., .04, 2., .04, .3, -.7], (n, 1))
    ref = np.tile([[100., .5], [100., -.5]], (n, 1, 1))
    pred = np.repeat(ref[:, None], 3, axis=1)
    pred[:, 2] += [.25, .005]
    return dict(X=x, pair=np.arange(n), group=np.arange(n)//2, prediction=pred,
                reference=ref, valid=np.ones((n, 3, 2), bool), reason=np.full(n, '', dtype='U8'),
                fallback=np.zeros((n, 2), bool))


class SyntheticEvaluation(unittest.TestCase):
    def test_release_before_design(self):
        with patch.object(adapter, 'design', side_effect=AssertionError('Design opened')):
            for split in ('test', 'stress', 'train'):
                with self.assertRaises(PermissionError):
                    adapter.execute(split, None)
                with self.assertRaises(PermissionError):
                    adapter.execute(split, None, pilot=True, release=Path('unused'))

    def test_manifest(self):
        names = adapter.required_files()
        hashes = {name:adapter.digest(adapter.ROOT/name) for name in names}
        now = datetime.now(timezone.utc)
        manifest = dict(stage='G1',approved=True,files=hashes, released_at=now.isoformat(), splits=['test'],
                        inputs={'test':'0'*64})
        with TemporaryDirectory() as folder:
            path = Path(folder)/'fixture.json'
            path.write_text(json.dumps(manifest))
            path.write_text(json.dumps(dict(manifest,approved=False)))
            with self.assertRaises(PermissionError):
                adapter.release_for('test',False,path)
            path.write_text(json.dumps(manifest))
            self.assertEqual(adapter.release_for('test', False, path), '0'*64)
            with self.assertRaises(PermissionError):
                adapter.release_for('stress', False, path)
            path.write_text(json.dumps(dict(manifest, released_at=(now+timedelta(days=1)).isoformat())))
            with self.assertRaises(PermissionError):
                adapter.release_for('test', False, path)
            hashes[adapter.MODEL] = '1'*64
            path.write_text(json.dumps(manifest))
            with self.assertRaises(PermissionError):
                adapter.release_for('test', False, path)

    def test_group_inference(self):
        data = fixture()
        result = adapter.summary(data, 'validation')
        self.assertIsNone(result['joint_target'])
        self.assertEqual(result['paired']['groups'], 4)
        np.testing.assert_allclose(result['paired']['mlp_upper95'], [.25, .005])
        pair = result['paired']['contrasts']['mlp_minus_guarded']
        np.testing.assert_allclose(pair['ci95'], [[.25, .25], [.005, .005]])
        # Hand-constructed losses only. No held-out features or labels are accessed.
        data['prediction'][:2, 2, :, 0] += 2.
        joint = adapter.summary(data, 'test')['joint_target']
        self.assertTrue(joint['point_pass'])
        self.assertFalse(joint['upper95_pass'])
        self.assertIsNone(adapter.summary(data, 'stress')['joint_target'])

    def test_common_keys_and_violations(self):
        data = fixture()
        data['reason'][0] = 'guard'
        data['valid'][2, 0, 0] = False
        data['prediction'][2, 0, 0] = np.nan
        data['prediction'][0, 2, 1, 0] = -1.
        data['prediction'][3, 2, 1, 1] = 2.
        result = adapter.summary(data, 'validation')
        self.assertEqual(result['matched'], 13)
        self.assertEqual(result['methods']['mlp']['reference_overlap'], 14)
        self.assertEqual(result['methods']['mlp']['price_violations'], 1)
        self.assertEqual(result['methods']['mlp']['delta_violations'], 1)
        self.assertEqual(result['methods']['scalar']['nonfinite'], 1)
        self.assertGreater(result['methods']['mlp']['delta']['maximum'], 2.)
        data['valid'][2, 0, 0] = True
        with self.assertRaises(ValueError):
            adapter.summary(data, 'validation')
