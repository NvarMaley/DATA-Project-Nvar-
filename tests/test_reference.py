"""OpenAI Codex assisted with mutated calendar and configuration checks for peer review."""
from copy import deepcopy
from pathlib import Path
import json
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
from spxv2 import calendar as cal, startup
from spxv2.stage import ROOT


class Reference(TestCase):
    def test_hold_counts_fixed(self):
        current=json.loads((ROOT/'config/session_reference.json').read_text())
        current.update(archives=22,months=168,month_ids=[f'{y}{m:02d}' for y in range(2010,2024)
                       for m in range(1,13)],inventory_matches_notice=True,missing_january_third_2023=True,
                       quote_members_read=0)
        self.assertTrue(cal.contract(current))
        for key,value in [('union_hash','changed'), ('quote_members_read',1),('calendar_sha256','changed'),
                          ('month_ids',current['month_ids'][1:]+[current['month_ids'][1]])]:
            with self.assertRaises(ValueError):
                cal.contract({**current,key:value})
        for group in ['annual','periods']:
            bad=deepcopy(current)
            next(iter(bad[group].values()))['repeats']+=1
            with self.assertRaises(ValueError):
                cal.contract(bad)

    def test_archive_membership(self):
        with self.assertRaises(ValueError):
            cal.confirm_file('201501','current.7z',{'201501':'other.7z'})
        with self.assertRaises(ValueError):
            cal.safe_read(None,SimpleNamespace(filename='root/market.7z'),[])
        with self.assertRaises(ValueError):
            cal.unique_mapping([('a',1),('a',2)])

    def test_manifest_includes_precision(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'config').mkdir()
            for p in (ROOT/'config').glob('*.json'):
                (root/'config'/p.name).write_bytes(p.read_bytes())
            f=root/'config/acceptance.json'
            with patch.object(startup,'ROOT',root):
                initial=startup.protocol()
                settings=json.loads(f.read_text())
                settings['bootstrap']['replicates']+=1
                f.write_text(json.dumps(settings))
                updated=startup.protocol()
                self.assertNotEqual(initial['settings_hash'],updated['settings_hash'])


if __name__=='__main__':
    main()
