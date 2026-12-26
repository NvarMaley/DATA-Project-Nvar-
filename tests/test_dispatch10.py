"""Acceptance checks for stage 10 release guard. OpenAI Codex assisted."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scripts.development10 import require_release
from spxv2.synthetic_dispatch import dispatch, publish
from spxv2.stage import digest


class DispatchTests(unittest.TestCase):
    def test_incomplete_or_drifted_release(self):
        with tempfile.TemporaryDirectory() as folder:
            main=Path(folder)
            area=main/'private/cloud09/fleet/evidence09'
            area.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError,'Awaiting'):
                require_release(main)
            book=main/'executed/09_calibration.ipynb'
            book.parent.mkdir()
            book.write_text('fixture notebook')
            index=area.parent/'c04-archive-index.jsonl'
            index.write_text('fixture')
            (main/'PROJECT_CHECKLIST.md').write_text('- [x] **C04**')
            publish(area/'published.json',dict(head='release'))
            publish(area/'all.json',dict(final=True,notebook=digest(book)))
            publish(area/'restored-final.json',dict(final=True,results=63184,index=digest(index)))
            publish(area/'publication-pin.json',dict(id='parent',sources={}))
            def check():
                with patch('scripts.development10.subprocess.check_output',
                           side_effect=['release','main','parent','']):
                    return require_release(main)
            self.assertEqual(check(),'release')
            index.write_text('different')
            with self.assertRaisesRegex(ValueError,'Unverified'):
                check()
            (area/'pause-publication').touch()
            with self.assertRaisesRegex(ValueError,'Paused'):
                check()

    def test_invalid_worker_count(self):
        for n in (0, -1, True):
            with self.assertRaises(ValueError):
                dispatch(None,n)
