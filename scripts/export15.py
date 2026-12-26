"""Export validation-only inputs from the verified 09 workspace. OpenAI Codex assisted."""
from pathlib import Path
import pandas as pd
import numpy as np
import duckdb
from spxv2.calibration_run import calendar,read,fit_reader,score_reader,load,digest

def matrix(frame):
    if not frame.side.isin(['C','P']).all():
        raise ValueError('Unknown side')
    return frame.assign(side=frame.side.map({'C':1,'P':-1}))[[
        'line','side','spot','k','days','rate','carry','bid','ask','mid','compatible']].to_numpy(float)

def export(folder, destination=None):
    root=Path(__file__).resolve().parents[1]
    dest=destination or root/'runs/validation15'
    dest.mkdir(parents=True,exist_ok=True)
    records=pd.read_csv(root/'evidence/calibration/fits.csv').set_index(['date','engine'])
    db=duckdb.connect(config={'threads':1})
    days=calendar(db).query("period=='validation'")
    assert len(days)==756 and days.d.min()>='2020-01-01' and days.d.max()<'2023-01-01'
    for month,block in days.groupby(days.d.str.replace('-','').str[:6]):
        paths={'fit':fit_reader(month),'score':score_reader(month)}
        hashes={role:digest(path) for role,path in paths.items()}
        panels={role:read(db,path) for role,path in paths.items()}
        for row in block.itertuples():
            day=row.d
            inputs={role:matrix(frame[frame.d==day]) for role,frame in panels.items()}
            score=inputs['score']
            assert len(inputs['fit'])==row.retained_fit and len(score)==row.score_total
            ready=np.isfinite(score[:,5:7]).all(axis=1)
            for engine in ('scalar','guarded'):
                path=folder/engine/(day+'.json.gz')
                assert digest(path)==records.loc[(day,engine),'sha256']
                obj=load(path)
                assert obj['date']==day and obj['inputs']==hashes and obj['engine']==engine
                saved=obj['score']
                assert saved['supported']==ready.sum() and saved['all_count']==len(score)
                pred=np.full(len(score),np.nan)
                if saved['status']=='priced':
                    pred[ready]=saved['predictions']
                    np.testing.assert_allclose(abs(pred[ready]-score[ready,9]).sum(),saved['absolute'],rtol=1e-11)
                inputs[engine]=pred
                if engine=='guarded':
                    inputs['guarded_params']=np.array(obj['params'] or [np.nan]*5)
            tmp=dest/(day+'.pending')
            with tmp.open('wb') as f:
                np.savez_compressed(f,date=day,source=row.source_status,**inputs)
            tmp.replace(dest/(day+'.npz'))
        print(month,len(block),flush=True)

if __name__=='__main__':
    import argparse
    from spxv2.calibration_run import cached_ledger
    parser=argparse.ArgumentParser()
    parser.add_argument('--destination',type=Path)
    args=parser.parse_args()
    export(cached_ledger(),args.destination)
