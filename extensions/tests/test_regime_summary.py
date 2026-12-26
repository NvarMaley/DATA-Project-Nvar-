"""Invented ANN02 fixtures only. No production labels or fitted networks."""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import regime_summary as s

a = s.ann


def roster():
    return [dict(group=i%3,date=f'{2010+i//6}-{i%6+1:02d}-04',vix=[11.,21.,31.][i%3])
            for i in range(30)]


def contrasts():
    rows = []
    for idx, d in enumerate(roster()):
        for subset,n in zip(a.SUBSETS,(1024,800,224)):
            for side in 'CP':
                for label,seed,m,r in a.pairs():
                    if not seed:
                        continue
                    # Cross-seed signs differ. The date-level estimate is idx-12.
                    gap = float(idx-12 + (seed-571202)*50)
                    rows.append(dict(law_index=idx, year=int(d['date'][:4]), **d, subset=subset,
                        side=side,comparison=label,seed=seed,n=n,first=m,reference=r,
                        price_gap=gap,delta_gap=-gap/100))
    return pd.DataFrame(rows)


def fake_results(root):
    """Write small constant synthetic prediction arrays and matching checksums."""
    gate = root/s.ev.GATE
    gate.parent.mkdir(parents=True)
    gate.write_text(json.dumps({'dates':roster()}))
    (root/'freeze.json').write_text('{}')
    z = np.linspace(.66,1.35,1024)
    points = np.column_stack((z,z*.07,z*.3))
    ood = np.zeros((1024,9),dtype=bool)
    ood[:177,0] = True
    rows = [a.fields(points,z+i/100,z+i/50) for i in range(len(a.METHODS))]
    p = a.pack(points,ood,a.METHODS,rows)
    p['guarded_fallback'] = np.zeros((1024,2),dtype=bool)
    tables = a.scores(p)
    tables['diagnostics'] = pd.DataFrame(dict(method=a.MODELS,arm=a.ARMS*3,
        seed=np.repeat(a.SEEDS,5), fd_n=1024, fd_half_n=1024))
    tables['timing'] = pd.DataFrame(dict(method=a.METHODS,threads=1,train_seconds=1.,
                                         cpu_seconds=1.,peak_rss_mib=100.,inference_seconds=.01))
    for i in range(30):
        folder = root/f'{i:02d}'
        folder.mkdir()
        (folder/'freeze.json').write_text(str(i))
        np.savez(folder/'train.npz',train_quadrature_retries=[0,0])
        np.savez(folder/'test.npz',test_quadrature_retries=[2,1])
        dest = folder/'result'
        if i==0:
            dest.mkdir()
            np.savez_compressed(dest/'predictions.npz',**p)
            for name, t in tables.items():
                t.to_csv(dest/(name+'.csv'),index=False)
            files = {f.name:s.sha(f) for f in dest.iterdir()}
        else:
            shutil.copytree(root/'00/result',dest)
        rec = dict(stage='ANN02',law_index=i,inputs=s.ev.identity(folder),files=files)
        (dest/'complete.json').write_text(json.dumps(rec))


class SummaryTests(unittest.TestCase):
    def test_date_first_and_sensitivities(self):
        dates, groups, years = s.summarize(contrasts())
        self.assertEqual((len(dates),len(groups),len(years)),(720,192,480))
        np.testing.assert_allclose(dates.price_gap,dates.law_index-12)
        self.assertTrue(dates.seeds.eq(3).all())
        for row in groups.itertuples():
            ids = np.arange(30)
            if row.group!=-1:
                ids = ids[ids%3==row.group]
            expected = (ids-12)*(1. if row.metric=='price' else -.01)
            omitted = [np.delete(expected,i).mean() for i in range(len(ids))]
            np.testing.assert_allclose([row.mean,row.median,row.minimum,row.maximum,
                                        row.loo_min,row.loo_max],
                                       [expected.mean(),np.median(expected),min(expected),max(expected),
                                        min(omitted),max(omitted)],atol=1e-12)
            self.assertEqual((row.negative,row.positive,row.ties),
                             ((expected<0).sum(),(expected>0).sum(),(expected==0).sum()))
        for row in years.itertuples():
            ids = [i for i in range(30) if (row.group==-1 or i%3==2)
                   and 2010+i//6!=row.omitted_year]
            self.assertEqual(row.dates,len(ids))
            self.assertEqual(row.n_low+row.n_mid+row.n_high,len(ids))
            self.assertAlmostEqual(row.mean,(np.mean(ids)-12)*(1 if row.metric=='price' else -.01))

    def test_missing_duplicate_wrong_seed_and_nan(self):
        df = contrasts()
        for bad in (df.iloc[1:],pd.concat([df,df.iloc[:1]]),df.assign(seed=571201),
                    df.assign(price_gap=np.nan),df.assign(group=0)):
            with self.assertRaises(ValueError):
                s.summarize(bad)

    def test_release_and_tampering(self):
        with TemporaryDirectory() as wd, patch.object(s.ev,'EXT',Path(wd)), \
             patch.object(s.ev,'require_freeze',return_value={'design_sha256':'fake'}):
            root = Path(wd)
            fake_results(root)
            tables = s.publish(root)
            self.assertTrue(tables['audit'].test_refined_panels.eq(2).all())
            self.assertTrue(tables['audit'].common.eq(1024).all())
            self.assertTrue(tables['audit'].out_of_support.eq(177).all())
            np.testing.assert_allclose(tables['dates'].query("comparison=='primary'").price_gap,2.)
            with self.assertRaisesRegex(ValueError,'exists'):
                s.publish(root)
            self.assertEqual(set(s.review(root)),set(s.TABLES))
            f = root/'summary/dates.csv'
            prev = f.read_bytes()
            f.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Changed summary'):
                s.review(root)
            f.write_bytes(prev)
            (root/'29/result/metrics.csv').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Changed law'):
                s.review(root)


if __name__=='__main__':
    unittest.main()
