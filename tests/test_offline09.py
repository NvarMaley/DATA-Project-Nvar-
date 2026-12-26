"""Public table reconstruction and drift rejection. OpenAI Codex assisted."""
import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from scripts.review09 import extract, build, ROOT


class Review(unittest.TestCase):
    def test_reconstruct(self):
        with TemporaryDirectory() as directory:
            folder=Path(directory)
            receipt,rows=extract()
            self.assertEqual(receipt['pending'],0)
            self.assertEqual(len(rows),4)
            self.assertEqual([r['priced'] for r in rows],[743,730,727,718])
            self.assertAlmostEqual(rows[0]['coverage'],1.)
            from contextlib import redirect_stdout
            from io import StringIO
            with redirect_stdout(StringIO()):
                build(folder)
            self.assertEqual(len((folder/'validation09.csv').read_text().splitlines()),5)

    def test_tampering(self):
        with TemporaryDirectory() as directory:
            folder=Path(directory)
            for key in ('executed','notebooks'):
                (folder/key).mkdir()
                shutil.copy(ROOT/key/'09_calibration.ipynb',folder/key)
            manifest=folder/'executed/index.json'
            shutil.copy(ROOT/'executed/index.json',manifest)
            target=folder/'executed/09_calibration.ipynb'
            target.write_text(target.read_text()+' ')
            with self.assertRaisesRegex(ValueError,'drift'):
                extract(folder)

    def test_per_engine_costs(self):
        ledger,_=extract()
        rows=ledger['cost_rows']
        self.assertEqual(len(rows),6)
        self.assertEqual(sum(r['physical'] for r in rows),ledger['actual'])
        for name in ['guarded','scalar']:
            subset=[r for r in rows if r['engine']==name]
            self.assertEqual(sum(r['starts'] for r in subset),9402)
            self.assertGreater(sum(r['cpu_seconds'] for r in subset),0)
