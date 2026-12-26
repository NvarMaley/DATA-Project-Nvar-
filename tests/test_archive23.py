"""Artificial annual archive, independent of live runs and test prices. Codex assisted."""
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile
import gzip
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import archive23 as archive
import release14


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return sha256(data).hexdigest()


def prediction(receipt, **arrays):
    buf = BytesIO()
    np.savez(buf, receipt=json.dumps(receipt), **arrays)
    return buf.getvalue()


def make_year(root):
    """First session missing, second has no prior fit, one thin session."""
    dates = pd.bdate_range('2023-01-03', periods=250).strftime('%Y-%m-%d').tolist()
    cal = pd.DataFrame(dict(day=dates, status=['missing']+['observed']*249))
    put(root/'evidence/01/calendar.csv', cal.to_csv(index=False).encode())
    prior = '2022-12-30'
    previous=archive.score23.prior_params(None,prior,'fixture')
    scores, receipts = [], []
    for i, day in enumerate(dates):
        source = cal.status[i]
        status = 'converged' if i else 'missing'
        files = [root/'runs'/f for f in archive.files(day)]
        common = dict(date=day, release_sha256=archive.MARKET)
        hashes = {}
        for method, path in zip(('scalar','guarded'), files):
            data = dict(common, engine=method, status=status, params=[i] if i else None)
            hashes[method] = put(path, gzip.compress(json.dumps(data).encode(), mtime=0))
        n = 2 if i else 0
        ready = i > 0 and i != 3
        receipt = dict(common, source=source, proof='fixture', fit_hashes=hashes,
                       fit={'params':[i] if i else None},params={m:[i] if i else None for m in hashes},
                       model_sha256=archive.score23.market.SHA, score_ready=ready)
        mid = np.full(n, 10.)
        pred = np.array([[10., 10.], [10., 10.], [11., 13.]])[:, :n]
        transfer = pred if i != 1 else np.full_like(pred, np.nan)
        compatible = np.array([True, False])[:n]
        daily = prediction(receipt, mid=mid, bid=mid-1, ask=mid+1, line=np.ones(n, int),
                           side=np.array([1,-1])[:n], compatible=compatible, fixed=pred, own=pred)
        lag = prediction(dict(receipt, prior=prior,prior_params=previous), transfer=transfer)
        previous=dict(receipt['params'],mlp=receipt['fit']['params'])
        receipts.append(dict(date=day, source=source, n_score=n, prior=prior, score_ready=ready,
                             compatible=int(compatible.sum()), scalar_status=status, guarded_status=status,
                             output_sha256=put(files[2], daily), transfer_sha256=put(files[3], lag)))
        for panel in ('fixed','own','transfer'):
            for sample in ('compatible','all'):
                # Independent hand calculation for the two test sides.
                eligible = int(ready) if sample == 'compatible' else n
                matched = 0 if i == 1 and panel == 'transfer' else eligible
                row = dict(date=day, panel=panel, sample=sample, eligible=eligible, matched=matched)
                for m in ('scalar','guarded','mlp'):
                    row[m+'_priced'] = matched
                    row[m+'_abs'] = (0.,1.,4.)[matched] if m == 'mlp' else 0.
                    row[m+'_sq'] = (0.,1.,10.)[matched] if m == 'mlp' else 0.
                    row[m+'_hits'] = min(matched,1) if m == 'mlp' else matched
                scores.append(row)
        prior = day
    out = root/'runs/score23'
    pd.DataFrame(receipts).to_csv(out/'receipts.csv', index=False)
    pd.DataFrame(scores).to_csv(out/'sessions.csv', index=False)
    for name in ('summary.csv','contrasts.csv'):
        (out/name).write_text('fixture\n')
    done = dict(stage='score23', scheduled=250, transfer=True, proof='fixture',
                release_sha256=archive.MARKET, model_sha256=archive.score23.market.SHA,
                files={n:archive.digest(out/n) for n in archive.TABLES})
    (out/'complete.json').write_text(json.dumps(done))
    return out


class ArchiveChecks(TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(TemporaryDirectory()))
        cls.folder = cls.root/'evidence/market23'
        stack.enter_context(patch.object(archive, 'ROOT', cls.root))
        stack.enter_context(patch.object(archive, 'FOLDER', cls.folder))
        stack.enter_context(patch.object(archive.score23,'signature',return_value='fixture'))
        stack.enter_context(patch.object(release14,'verify',return_value=None))
        cls.source = make_year(cls.root)
        archive.package()

    def change(self, path, data):
        self.addCleanup(path.write_bytes, path.read_bytes())
        path.write_bytes(data)

    def replace_table(self, name, col, value):
        path = self.folder/name
        df = pd.read_csv(path)
        df.loc[0,col] = value
        self.change(path, df.to_csv(index=False).encode())
        done = self.folder/'complete.json'
        receipt = json.loads(done.read_text())
        receipt['files'][name] = archive.digest(path)
        self.change(done, json.dumps(receipt).encode())

    def test_restore_exact_inventory(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            archive.verify(self.folder, restore=dest)
            paths = [p.relative_to(dest) for p in dest.rglob('*') if p.is_file()]
            self.assertEqual(len(paths), 1000)
            for p in paths:
                self.assertEqual((dest/p).read_bytes(), (self.root/'runs'/p).read_bytes())
            with self.assertRaises(FileExistsError):
                archive.verify(self.folder, restore=dest)

    def test_reject_changed_month(self):
        path = self.folder/'2023-01.zip'
        self.change(path, path.read_bytes()+b'x')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            archive.verify(self.folder)

    def test_reject_rehashed_unknown_member(self):
        path = self.folder/'2023-01.zip'
        self.addCleanup(path.write_bytes, path.read_bytes())
        with ZipFile(path,'a') as z:
            z.writestr('../unlisted',b'x')
        index = self.folder/'archives.json'
        hashes = json.loads(index.read_text())
        hashes[path.name] = archive.digest(path)
        self.change(index, json.dumps(hashes).encode())
        with self.assertRaisesRegex(ValueError, 'inventory'):
            archive.verify(self.folder)

    def test_reject_rehashed_calendar_change(self):
        self.replace_table('receipts.csv','source','observed')
        with self.assertRaisesRegex(ValueError, 'calendar'):
            archive.tables(self.folder)

    def test_reject_rehashed_lookahead(self):
        self.replace_table('receipts.csv','prior','2023-01-04')
        with self.assertRaisesRegex(ValueError, 'lag'):
            archive.verify(self.folder)

    def test_reject_rehashed_session_total(self):
        self.replace_table('sessions.csv','mlp_abs',1.)
        with self.assertRaises(AssertionError):
            archive.verify(self.folder)

    def test_reject_edited_table(self):
        self.change(self.folder/'summary.csv',b'wrong')
        with self.assertRaisesRegex(ValueError, 'Changed table'):
            archive.tables(self.folder)

    def test_atomic_restore_on_late_failure(self):
        path=self.folder/'2023-12.zip'
        self.change(path,path.read_bytes()+b'x')
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)/'restored'
            with self.assertRaisesRegex(ValueError,'checksum'):
                archive.restore_to(dest)
            self.assertFalse(dest.exists())
