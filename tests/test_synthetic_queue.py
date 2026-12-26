"""Stage 10 interruption and strict reconciliation controls. Codex assisted."""
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from spxv2.synthetic_queue import jobs, run_chunk
from spxv2.heston_scalar import ScalarCompiler
from spxv2.heston_cases import BASE


class QueueTests(TestCase):
    def test_coverage(self):
        plan = list(jobs())
        for split, total in [('train', 44800), ('validation', 9600)]:
            rows = [i for key, a, b in plan if key == split for i in range(a, b)]
            self.assertEqual(rows, list(range(total)))
        self.assertEqual(len(plan), 213)
        for key in ('test', 'stress'):
            with self.assertRaises(ValueError):
                run_chunk(None, (key, 0, 16), None)

    def test_resume_and_damage(self):
        BASE.mkdir(parents=True, exist_ok=True)
        compiler = ScalarCompiler()
        job = 'train', 0, 16
        with TemporaryDirectory() as folder:
            path, count, mode = run_chunk(folder, job, compiler)
            self.assertEqual((count, mode), (32, 'created'))
            with patch('spxv2.synthetic_queue.development_chunk', side_effect=AssertionError):
                self.assertEqual(run_chunk(folder, job, compiler), (path, 32, 'reused'))
                with np.load(path, allow_pickle=False) as data:
                    arrays = dict(data)
                arrays['price'][0, 1] += 1.
                np.savez_compressed(path, **arrays)
                with self.assertRaisesRegex(ValueError, 'parity'):
                    run_chunk(folder, job, compiler)

    def test_ordered_merge(self):
        from spxv2.synthetic_design import design
        from spxv2.synthetic_merge import reconcile
        from spxv2.gp_design import partitions
        from spxv2.mlp_design import check_development, paired_rows
        BASE.mkdir(parents=True, exist_ok=True)
        compiler = ScalarCompiler()
        plan = [('train', 0, 16), ('train', 16, 32), ('validation', 0, 16)]
        tiny = {k: {field: a[:32 if k=='train' else 16] for field, a in data.items()}
                for k, data in design().items() if k in ('train', 'validation')}
        with TemporaryDirectory() as folder, patch('spxv2.synthetic_merge.design', return_value=tiny), \
                patch('spxv2.synthetic_merge.jobs', return_value=plan):
            for job in plan[:0:-1]:
                run_chunk(folder, job, compiler)
            with self.assertRaisesRegex(ValueError, '1 missing'):
                reconcile(folder, compiler)
            path, _, _ = run_chunk(folder, plan[0], compiler)
            frames, receipts = reconcile(folder, compiler)
            self.assertEqual([x['start'] for x in receipts], [0, 16, 0])
            self.assertEqual(sum(x['valid_sides'] for x in receipts), 96)
            partitions(frames['train'], frames['validation'])
            check_development(*(paired_rows(f['X'], f['group'], f['pair'], f['split'])
                                for f in frames.values()))
            path.with_name('duplicate.npz').write_bytes(path.read_bytes())
            with self.assertRaisesRegex(ValueError, '1 unexpected'):
                reconcile(folder, compiler)
