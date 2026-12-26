"""Fresh-kernel stage 09 exercise on invented prices. OpenAI Codex assisted."""
import numpy as np
import pandas as pd
from .calibration import STARTS, contracts, fit, prices
from .heston_scalar import ScalarCompiler
from .heston_cases import BASE


def invented_panel(compiler):
    rows=[]
    for days in (21,45,91,182,300):
        for strike in range(2150,2900,50):
            rows.append(dict(spot=2500., k=strike, expiry=days, days=days,
                rate=.025, carry=.01, side='C' if strike>=2500 else 'P',
                role='score' if (strike-2150)//50%3==1 else 'fit'))
    data=pd.DataFrame(rows)
    data['mid'], _ = prices(contracts(data),np.array([.045,1.7,.05,.35,-.55]),'scalar',compiler)
    data['bid']=data.mid-.025
    data['ask']=data.mid+.025
    if data.bid.min()<0:
        raise ArithmeticError('Invalid demonstration quotes')
    return data


def demonstration():
    BASE.mkdir(parents=True,exist_ok=True)
    compiler=ScalarCompiler()
    sample=invented_panel(compiler)
    fitrows=sample[sample.role=='fit'].copy()
    score=sample[sample.role=='score'].copy()
    if len(fitrows)!=50 or len(score)!=25 or set(fitrows.index)&set(score.index):
        raise ValueError('Incorrect price split')
    frozen={}
    for engine in ('scalar','guarded'):
        result=fit(fitrows,engine,compiler)
        if result['params'] is None or len(result['starts'])!=3:
            raise ArithmeticError('Calibration failure in clean demonstration')
        if any(start['actual']>100 for start in result['starts']):
            raise ValueError('Excess true calls')
        frozen[engine]=result
    summary=[]
    for engine,result in frozen.items():
        prediction,fallback=prices(contracts(score),result['params'],engine,compiler)
        error=prediction-score.mid.to_numpy()
        summary.append(dict(engine=engine,starts=len(result['starts']),exit=result['status'],
                            calls=sum(start['actual'] for start in result['starts']),
                            fit_loss=result['loss'],score_mae=float(abs(error).mean()),
                            score_rmse=float(np.sqrt(np.mean(error**2))),fallback=fallback))
    return pd.DataFrame(summary)
