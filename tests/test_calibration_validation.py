"""Notebook 09 paired-denominator and selection checks. OpenAI Codex assisted."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from spxv2.calibration_sensitivity import select, jobs
from spxv2.calibration_tables import paired, summary

class CalibrationReportingTests(unittest.TestCase):
    def test_quote_and_session_weights(self):
        d = pd.DataFrame(dict(engine=['scalar']*3,mode=['fit']*3,source=['observed']*3,
            priced=[1,10,0],total=[1,10,2],hits=[1,0,0],absolute=[1,30,0],
            mae=[1,3,np.nan],mse=[1,9,np.nan],coverage=[1,0,np.nan]))
        r = summary(d).iloc[0]
        self.assertEqual(r.mae,2)
        self.assertAlmostEqual(r.quote_mae,31/11)
        self.assertEqual(r.unpriced,2)
        self.assertEqual((r.lower,r.upper),(1/13,3/13))

    def test_missing_session_breaks_the_block(self):
        dates=pd.bdate_range('2020-01-01',periods=756).strftime('%Y-%m-%d')
        frame=pd.DataFrame([dict(date=d,engine=e,mode='fit',mae=float(e=='guarded') if i!=25 else np.nan)
                            for i,d in enumerate(dates) for e in ('guarded','scalar')])
        checks=paired(frame)
        self.assertTrue((checks.days==755).all())
        self.assertTrue((checks.runs==len(set(dates.str[:4]))+1).all())
        self.assertTrue((checks.lower==1).all() and (checks.upper==1).all())

    def test_paired_sampling(self):
        table = pd.DataFrame([dict(fingerprint=str(i),side=side,expiry='2022-06-01',
                                  spot=100,k=100+i*.01,role='fit') for i in range(8) for side in 'CP'])
        for variant,n in [('half',4),('restricted',3)]:
            data = select(table.sample(frac=1,random_state=12),variant)
            self.assertEqual(data.fingerprint.nunique(),n)
            self.assertTrue((data.groupby('fingerprint').size()==2).all())
            self.assertEqual(set(data.fingerprint),set(select(table,variant).fingerprint))
        self.assertEqual(select(table.assign(role='score'),'restricted').fingerprint.nunique(),2)

    @patch('spxv2.calibration_sensitivity.calendar')
    def test_calendar(self,calendar):
        calendar.return_value=pd.DataFrame(dict(d=['2022-06-01','2022-07-01'],fit_ready=[True,True]))
        with self.assertRaises(ValueError):
            jobs('202301')
        self.assertFalse(any(t[3] in ('am','pm') for t in jobs('202206')))
        self.assertEqual(len(jobs('202207')),24)
        self.assertEqual(len(jobs('202206')),20)
