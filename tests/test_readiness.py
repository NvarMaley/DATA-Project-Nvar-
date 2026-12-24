"""Source integrity checks on invented bytes. OpenAI Codex assisted."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from spxv2 import readiness


class SourceChecks(unittest.TestCase):
    def test_same_length_change_and_baseline_loss(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            (root / 'config').mkdir()
            names = [str(i) for i in range(9)]
            (root / 'config/scope.json').write_text(json.dumps(dict(sources=names, local=[])))
            for name in names:
                (root / name).write_bytes(b'abc')
            rows = readiness.fingerprint([root / name for name in names])
            expected = readiness.sha256(json.dumps(rows, sort_keys=True, indent=2).encode()).hexdigest()
            with patch.object(readiness, 'ROOT', root), patch.object(readiness, 'REFERENCE', expected), patch.dict(
                    readiness.os.environ, {'SPX_ARCHIVES': work}):
                self.assertEqual(readiness.prepare()['receipt'], expected)
                reference = root / 'runs/inventory/00_protocol/baseline.json'
                reference.write_bytes(b'bad')
                with self.assertRaises(ValueError):
                    readiness.prepare()
                reference.unlink()
                (root / '2').write_bytes(b'abd')
                with self.assertRaises(ValueError):
                    readiness.prepare()
                self.assertFalse(reference.exists())
                (root / '2').write_bytes(b'abc')
                self.assertEqual(readiness.prepare()['receipt'], expected)
