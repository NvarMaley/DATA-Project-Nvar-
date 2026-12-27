"""ANN02 scheduling, input and resume checks. No scientific jobs are launched."""
import contextlib
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import regime_rebuild as r


class Rebuild(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.root = Path(tmp.name)
        self.addCleanup(tmp.cleanup)

    def test_seal_and_resume(self):
        for i in r.ev.INDICES:
            (self.root/i).mkdir()
            (self.root/i/'train.npz').write_bytes(i.encode())
        def dummy(root,key):
            return r.sha(root/key/'train.npz')
        with patch.object(r,'validate_labels',side_effect=dummy):
            doc = r.make_design(self.root)
            self.assertEqual(doc['trial_count'],450)
            self.assertEqual(set(doc['pins']),r.ev.REQUIRED)
            self.assertEqual(doc,r.make_design(self.root))
            (self.root/'29/train.npz').write_bytes(b'altered')
            with self.assertRaises(ValueError):
                r.make_design(self.root)
            self.assertEqual(doc,r.ev.design(self.root)[1])

    def test_no_sealing_preexisting_fits(self):
        (self.root/'00/jobs').mkdir(parents=True)
        (self.root/'00/jobs/05.npz').touch()
        with self.assertRaisesRegex(ValueError,'Existing fits'):
            r.make_design(self.root)

    def test_synthetic_label_checks(self):
        (self.root/'00').mkdir()
        path = self.root/'00/train.npz'
        z = dict(train_law_index=0,train_law_params=r.trainer.law(0)['law_params'])
        for split,n in [('train',2),('val',1)]:
            z[split+'_x'] = np.array([[1.,.04,.1],[1.,.05,.4]] if n==2 else [[1.,.06,.5]])
            z[split+'_y'] = np.full(n,.1)
            z[split+'_delta'] = np.full(n,.5)
            for name in ('refinement_y','refinement_delta','error_estimate_y','error_estimate_delta','cap','neval'):
                z[split+'_'+name] = np.zeros(n)
        with patch.object(r.trainer,'COUNTS',(2,1)),patch.object(r.ev.ann,'check_split'):
            np.savez(path,**z)
            self.assertEqual(r.validate_labels(self.root,'00'),r.sha(path))
            z['train_refinement_y'][1]=.001
            np.savez(path,**z)
            with self.assertRaisesRegex(ValueError,'Refinement'):
                r.validate_labels(self.root,'00')

    def test_resumption_and_freeze_before_reserved_access(self):
        with patch.object(r,'run') as launch,patch.object(r.ev,'require_freeze') as gate:
            gate.side_effect = ValueError('Unsealed')
            with self.assertRaisesRegex(ValueError,'Unsealed'):
                r.reserved(self.root)
            launch.assert_not_called()
            gate.side_effect = None
            for i in r.ev.INDICES:
                (self.root/i).mkdir()
                if i!='05':
                    (self.root/i/'test.npz').touch()
            r.reserved(self.root)
            launch.assert_called_once_with('regime_data','--index',5,'--test',self.root/'05/test.npz')

    def test_summary_verify_and_archive_protection(self):
        with patch.object(r,'run') as launch,patch.object(r.ev,'require_freeze'):
            for i in r.ev.INDICES:
                (self.root/i/'result').mkdir(parents=True)
                (self.root/i/'result/complete.json').touch()
            r.summary(self.root)
            self.assertEqual(launch.call_count,2)
            (self.root/'summary').mkdir()
            launch.reset_mock()
            r.summary(self.root)
            launch.assert_called_once_with('regime_summary','--root',self.root,'--verify')
            with self.assertRaises(ValueError):
                r.rebuild(r.ev.DEFAULT,'all')

    def test_exclusive_lock_closes_on_interrupt(self):
        with patch.object(r,'verify',side_effect=lambda root:r.rebuild(root,'verify')), \
                contextlib.redirect_stdout(StringIO()):
            with self.assertRaises(BlockingIOError):
                r.rebuild(self.root,'verify')
        self.assertEqual(r.LOCK.get(),())


if __name__=='__main__':
    unittest.main()
