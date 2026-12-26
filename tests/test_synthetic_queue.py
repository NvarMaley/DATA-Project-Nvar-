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
