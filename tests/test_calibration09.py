"""Calendar restriction, source separation and call budget controls. OpenAI Codex assisted."""
from unittest import TestCase
from unittest.mock import patch
import duckdb
import numpy as np
from spxv2.calibration import adequate, weights
from spxv2.calibration_run import (PROOF, fit_reader, score_reader, read, calendar,
                                    evaluate, population)


class BaselineChecks(TestCase):
    def test_no_reserved_or_ambiguous_paths(self):
        for name in ('202301','202213','202212/../202301','200912','2010010',None):
            for reader in (fit_reader,score_reader):
                with self.assertRaises(PermissionError):
                    reader(name)
        with self.assertRaises(PermissionError):
            population('201001','other')
        self.assertEqual(len(PROOF['days']),6544+1512)

    def test_observation_roles(self):
        with duckdb.connect(config={'threads':1}) as db:
            day = calendar(db).iloc[0]
            sample = read(db,fit_reader('201001'))
            quotes = read(db,score_reader('201001'))
        sample = sample[sample.d==day.d]
        quotes = quotes[quotes.d==day.d]
        self.assertEqual(len(sample),day.retained_fit)
        self.assertEqual(len(quotes),day.score_total)
        self.assertEqual(len(np.intersect1d(sample.line,quotes.line)),0)
        self.assertTrue(sample.compatible.all())
        with patch('spxv2.calibration_run.prices',side_effect=AssertionError('no valid parameters')):
            result = evaluate(quotes,None,'scalar',None)
        self.assertEqual(result['status'],'no_parameters')

    def test_objective_and_thresholds(self):
        w = weights(np.array([.1,.5,2.]))
        np.testing.assert_allclose(w,[4/8.25,4/8.25,.25/8.25])
        self.assertAlmostEqual(np.linalg.norm(np.sqrt(w)*[1,2,3]),np.sqrt(22.25/8.25))
        for label,n,m in [('fit',50,5),('score',25,3)]:
            self.assertTrue(adequate(n,m,label))
            self.assertFalse(adequate(n-1,m,label))
            self.assertFalse(adequate(n,m-1,label))

    def test_entire_pretest_pair_separation(self):
        counts = [0,0]
        with duckdb.connect(config={'threads':1}) as db:
            for year in range(2010,2023):
                for month in range(1,13):
                    label = f'{year}{month:02d}'
                    for i,(view,reader) in enumerate([('train',fit_reader),('holdout',score_reader)]):
                        panel = db.read_parquet(str(reader(label)))
                        counts[i] += panel.count('*').fetchone()[0]
                        panel.create_view(view,replace=True)
                    self.assertIsNone(db.execute('select 1 from train join holdout using(d,line) limit 1').fetchone(),label)
        self.assertEqual(counts,[10850091,4948431])
