"""Adverse and replay tests for C04. OpenAI Codex assisted."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import c04 as c
import c04_panels as p


class Controls(unittest.TestCase):
    def test_exact_task_register(self):
        d=c.dates()
        keys=c.tasks(d)
        self.assertEqual(len(keys),63184)
        self.assertEqual(len(set(keys)),63184)
        self.assertEqual(len(set(k[0] for k in keys)),3134)
        self.assertEqual(len([k for k in keys if k[2] in ('am','pm')]),504)
        with self.assertRaises(ValueError):
            p.variants('202301')

    def test_mixed_compatibility_and_missing_score(self):
        original=pd.DataFrame(dict(line=range(30),side='C',fingerprint=range(30),
                                   expiry=np.arange(30)%3,compatible=True))
        variant=original.copy()
        original.loc[:1,'compatible']=False
        variant.loc[2:3,'compatible']=False
        a=pd.Series(np.arange(30),dtype=float)
        b=a+1
        record=p.paired(original,variant,a,b)
        self.assertEqual((record['common'],record['wide_n']),(26,30))
        self.assertTrue(record['supported'])
        self.assertAlmostEqual(record['main_changed']-record['main_base'],26.)
        b[:]=np.nan
        missing=p.paired(original,variant,a,b)
        self.assertFalse(missing['supported'])
        self.assertTrue(np.isnan(missing['main_changed']))
        variant.loc[0,'side']='P'
        with self.assertRaises(ValueError):
            p.paired(original,variant,a,b)

    def test_gap_preserving_resampling(self):
        years=np.repeat([2019,2020],7).astype(np.int16)
        good=np.ones(14,dtype=bool)
        good[2:4]=False
        ids,n,short=c.draw_indices(years.tobytes(),good.tobytes(),3)
        self.assertEqual((n,short),(3,2))
        self.assertEqual(ids.shape,(2000,12))
        self.assertTrue(good[ids].all())
        self.assertTrue((years[ids[:,:5]]==2019).all())
        self.assertTrue((years[ids[:,5:]]==2020).all())
        self.assertTrue(np.isin(ids[:,0],[0,4]).all())
        x=np.where(good,1.,np.nan)
        ci=c.interval(x,years,3)
        self.assertEqual((ci['lo'],ci['hi']),(1.,1.))

    def test_quote_and_session_estimands(self):
        x=np.tile([0.,2.,1.,4.,1.],8)
        weights=np.tile([1.,1.,1.,20.,1.],8)
        years=np.repeat(2017,len(x))
        # With exactly repeating five-session blocks every possible draw
        # has the same two estimands, so weighting mistakes are observable.
        pair=c.interval(x,years,5,weights)
        self.assertEqual(pair['replicates'],2000)
        for bound in ('lo','hi'):
            self.assertAlmostEqual(pair[bound],x.mean())
            self.assertAlmostEqual(pair['quote_'+bound],np.average(x,weights=weights))
        weights[4]=0.
        with self.assertRaises(ValueError):
            c.interval(x,years,5,weights)
        short=c.interval(x[:9],years[:9],5)
        self.assertEqual(short['replicates'],0)
        for key in ('p','quote_p','lo','quote_lo','hi','quote_hi'):
            self.assertTrue(np.isnan(short[key]))

    def test_role_reconstruction_and_restricted_keys(self):
        data=p.populations('202212')
        fit,hold,inp,score=p.panels(data,'2022-12-30','restricted')
        self.assertTrue(set(fit.fingerprint).isdisjoint(hold.fingerprint))
        self.assertLess(len(inp),len(fit))
        self.assertLess(len(score),len(hold))
        self.assertEqual(len(p.select(fit,'half').fingerprint.unique()),fit.fingerprint.nunique()//2)
        for variant in ('am','pm'):
            _,_,a,b=p.panels(data,'2022-12-30',variant)
            self.assertTrue(a.reporting_label.eq(variant.upper()).all())
            self.assertTrue(b.reporting_label.eq(variant.upper()).all())

    def test_fragmented_support(self):
        x=np.arange(80,dtype=float)
        x[1::2]=np.nan
        years=np.full(len(x),2020)
        row=c.interval(x,years,20)
        self.assertEqual(row['days'],40)
        self.assertEqual(row['short_days'],40)
        self.assertTrue(row['descriptive'])
        self.assertEqual(row['replicates'],0)
        for col in ('p','lo','hi','quote_p','quote_lo','quote_hi'):
            self.assertTrue(np.isnan(row[col]))
        # Annual boundaries cannot bridge the two ten-session runs.
        y=np.repeat(np.arange(2016,2020),10)
        self.assertTrue(c.interval(np.arange(40.),y,20)['descriptive'])
        self.assertFalse(c.interval(np.arange(40.),y,10)['descriptive'])

    def test_first_month_replay_and_corruption(self):
        d=c.dates().query("month=='201001'")
        data=c.load_months(c.DATA,['201001'])
        self.assertEqual(len(data),120)
        with self.assertRaises(ValueError):
            c.validate(pd.concat([data,data.iloc[:1]]),d)
        for col,val in [('calls',301),('receipt','broken'),('common',10000000),('date','2023-01-03')]:
            changed=data.copy()
            changed.loc[0,col]=val
            with self.assertRaises(ValueError):
                c.validate(changed,d)
        summary,test=c.tables(data,d)
        self.assertEqual(len(summary),72)
        main=summary[summary['sample']=='primary']
        self.assertEqual(main.calls.sum(),data.calls.sum())
        self.assertAlmostEqual(main.cpu.sum(),data.cpu.sum())
        for a,b in zip(('original_score','n_score','compatible','common'),
                       ('n_score','compatible','common','sides')):
            self.assertTrue(main[a].ge(main[b]).all())
        for arm in ('base','alt'):
            counts=[arm+'_'+state+'_days' for state in ('priced','no_inputs','no_parameters','pricing_failure')]
            self.assertTrue(main[counts].sum(axis=1).eq(main.fit_ready).all())
        self.assertEqual(len(test),216)
        self.assertTrue(test.loc[~test.descriptive,'replicates'].eq(2000).all())
        self.assertTrue(test.loc[test.descriptive,'holm'].isna().all())


if __name__=='__main__':
    unittest.main()
