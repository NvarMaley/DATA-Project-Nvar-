"""Synthetic reserved-access and accounting regressions. OpenAI Codex assisted."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import json
from spxv2.census import allow, count_archive
from spxv2.session_counts import rollup


class GuardTests(TestCase):
    def test_partition_log(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / 'fixture'
            allow(['201001', '202212'], log)
            for invalid in (['202301'], ['202212','202301'], [], ['201001','201001'], ['../202312']):
                with self.assertRaises(PermissionError):
                    allow(invalid, log)
            attempts = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual([r['allowed'] for r in attempts], [True] + [False]*5)
            self.assertTrue(all(r['utc'] for r in attempts))

    def test_path(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sealed.7z'
            path.symlink_to(Path(tmp) / 'unknown')
            with self.assertRaises(PermissionError):
                count_archive(path, ['201001'], Path(tmp) / 'audit', 'unused')
            with self.assertRaises(PermissionError):
                count_archive(path, ['202301'], Path(tmp) / 'audit', 'unused')

    def test_month_rollup(self):
        monthly = {f'{y}{m:02d}': None if y == 2023 else 0
                   for y in range(2010, 2024) for m in range(1,13)}
        monthly['202212'] = 7
        annual, splits = rollup(monthly, {'development': [2010,2019],
                                         'validation': [2020,2022], 'test':[2023,2023]})
        self.assertEqual(annual[2010], 0)
        self.assertEqual(splits, {'development':0,'validation':7,'test':None})

    def test_reject_extra_or_missing_date(self):
        from spxv2.session_counts import balance
        audit = {'dates': [dict(day='2010-01-04', year=2010, status='observed')]}
        for counts in ({}, {'2010-01-04': 1, '2023-01-04': 1}, {'2010-01-04': 0},
                       {'2010-01-04': True}):
            with self.assertRaises(ValueError):
                balance(audit, counts)
