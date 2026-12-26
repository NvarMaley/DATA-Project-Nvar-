"""Reconcile the saved 2010–22 IV summary and independently invert the real sample. Codex assisted."""
import json
import math
import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr
from .stage import ROOT,digest
from .iv_evidence import MONTHS,validate_release

FOLDER=ROOT/'evidence/05'


def read():
    files=json.loads((FOLDER/'manifest.json').read_text())
    if set(files)!={'summary.json','monthly.csv','static.csv','calendar.csv','denominators.csv',
                   'smile.png','slice.parquet'}:
        raise ValueError('Unexpected IV evidence inventory')
    for name,sha in files.items():
        if digest(FOLDER/name)!=sha:
            raise ValueError('Changed evidence '+name)
    report=json.loads((FOLDER/'summary.json').read_text())
    if report['test_open'] or report['months']!=156 or report['image']!=files['smile.png']:
        raise ValueError('Invalid IV release')
    validate_release(report['total'],report['counts'],report['quality'])
    days,months,dist,shape=[pd.read_csv(FOLDER/(name+'.csv'),float_precision='round_trip')
                            for name in ('calendar','monthly','denominators','static')]
    if (not days.d.is_unique or not days.d.between('2010-01-01','2022-12-31').all()
            or tuple(months.month_key.astype(str))!=MONTHS or tuple(shape.month.astype(str))!=MONTHS):
        raise ValueError('Missing or out-of-scope data')
    for a,b in [('raw_sides','physical'),('fit_before','calibration'),('score_total','score'),
                ('retained_fit','fit_ok05'),('score_ok','score_ok05')]:
        np.testing.assert_array_equal(days[a],days[b])
    np.testing.assert_array_equal(days.selected,days.calibration+days.score)
    np.testing.assert_array_equal(days.solved,days.fit_ok05+days.score_ok05)
    summary=[len(days),int((days.source_status=='missing').sum()),
             *days[['physical','selected','calibration','score','fit_ok05','score_ok05','solved']].sum(),
             int((days.selected-days.solved).sum())]
    np.testing.assert_array_equal(summary,report['total'])
    grouped=days.groupby(days.d.str[:7].str.replace('-',''))[['physical','selected','solved']].sum()
    np.testing.assert_array_equal(grouped.to_numpy(),np.column_stack((months.population,shape.sides,months.usable)))
    np.testing.assert_array_equal(shape.iloc[:,1:].sum(),report['shapes'])
    for role,status,count,_ in report['counts']:
        if dist.loc[(dist.role==role)&(dist.status==status),'n'].sum()!=count:
            raise ValueError('Incorrect IV denominator')
    if dist.n.sum()!=summary[2] or max(months.max_reprice)>1e-7:
        raise ValueError('Inconsistent inversion evidence')
    return report,days,months,dist,shape


def invert_slice():
    """Use a direct signed normal formula, independently from the compiled parity route."""
    with duckdb.connect() as db:
        sample=db.read_parquet(str(FOLDER/'slice.parquet')).df()
    if (sample.duplicated(['d','line','side']).any() or set(sample.days)!={30,86,177} or
            not sample.d.eq(pd.Timestamp('2019-01-02')).all() or len(sample)!=1149):
        raise ValueError('Incorrect real sample')
    np.testing.assert_allclose(sample.mid,(sample.bid+sample.ask)/2,rtol=0,atol=1e-10)
    roots=[]
    slopes=[]
    for row in sample.itertuples():
        d,f,k,t=row.discount,row.fwd,row.k,row.days/365
        sign=1 if row.side=='C' else -1
        lower=d*max(sign*(f-k),0.)
        upper=d*(f if sign>0 else k)
        if row.mid<lower:
            if row.status!='below':
                raise ValueError('Incorrect lower bound flag')
            roots.append(np.nan)
            slopes.append(np.nan)
            continue
        if not lower<row.mid<upper or row.status!='success':
            raise ValueError('Unexpected price or label')
        def price(sigma,forward=f):
            scale=sigma*math.sqrt(t)
            h=math.log(forward/k)/scale+scale/2
            return d*sign*(forward*ndtr(sign*h)-k*ndtr(sign*(h-scale)))
        root=brentq(lambda vol:price(vol)-row.mid,1e-8,8,xtol=1e-13,rtol=1e-14)
        if abs(price(root)-row.mid)>1e-7:
            raise ArithmeticError('Root failed repricing')
        roots.append(root)
        eps=1e-6
        slopes.append((price(root,f*(1+eps))-price(root,f*(1-eps)))/(2*row.spot*eps))
    np.testing.assert_allclose(roots,sample.iv,rtol=0,atol=1e-7,equal_nan=True)
    np.testing.assert_allclose(slopes,sample.delta,rtol=0,atol=2e-7,equal_nan=True)
    return sample.assign(scipy_iv=roots,bumped_delta=slopes)
