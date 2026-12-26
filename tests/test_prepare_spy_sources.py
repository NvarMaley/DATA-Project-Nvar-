"""Small, offline chapter 19 input checks. No pricing or training."""
import hashlib
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import prepare_spy_sources as sp


class SourcePreparation(unittest.TestCase):
    def test_exact_payload_from_loose_and_wrapped_file(self):
        with TemporaryDirectory() as d:
            path = Path(d)/'rates.csv'
            path.write_bytes(b'example\r\n')
            digest = sp.file_hash(path)
            sample = Path(d)/'sample.zip'
            member = 'release/raw/rates.csv'
            with ZipFile(sample, 'x') as archive:
                archive.write(path, member)
            for src in (path, sample):
                self.assertEqual(sp.source(src, member, digest), path.read_bytes())
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                sp.source(sample, member, '0'*64)
            with self.assertRaisesRegex(ValueError, 'Missing'):
                sp.source(sample, 'another', digest)

    def test_no_replacement_or_corrupt_payload(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(FileExistsError):
                sp.stage(Path(d), Path(d))
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            sp.checked_copy(io.BytesIO(b'changed'), io.BytesIO(), '0'*64, 'year')

    def test_mirror_directory_and_csv_order(self):
        with TemporaryDirectory() as d:
            raw = Path(d)
            file = raw/'underlying_prices.parquet'
            with duckdb.connect(config={'threads': 1}) as db:
                db.execute("""COPY (SELECT day AS date, 1 AS open, 3 AS high, 1 AS low,
                    2 AS close, 2 AS adjusted_close, 17 AS volume, 0 AS dividend_amount,
                    1 AS split_coefficient FROM (VALUES ('2008-01-03'),('2008-01-02')) t(day))
                    TO ? (FORMAT PARQUET)""", [str(file)])
            csv = sp.stock_csv(file)
            self.assertEqual(csv.splitlines()[1], b'2008-01-02,1,3,1,2,2,17,0,1')
            self.assertIn(b'\r\n', csv)
            hashes = {'stock': hashlib.sha256(csv).hexdigest()}
            checks = {}
            for year in range(2008, 2026):
                f = raw/f'options_{year}.parquet'
                f.write_bytes(str(year).encode())
                hashes[str(year)] = sp.file_hash(f)
                checks[year] = dict(rows=1, basic=1)
            with patch.object(sp, 'UNDERLYING', sp.file_hash(file)):
                sp.package(raw, raw, hashes, checks)
            with ZipFile(raw/(sp.SPY+'.zip')) as z:
                self.assertEqual(len(z.namelist()), 21)
                self.assertEqual(z.read(sp.SPY+'/spy_underlying_daily.csv'), csv)


if __name__ == '__main__':
    unittest.main()
