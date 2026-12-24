"""Development-only calibration invariance and parameter transfer."""
from spxv2.calibration_run import (BASE,digest_key,signature,fit_reader,score_reader,
    read,load,save,fit,evaluate,ScalarCompiler,ENGINES)
from spxv2.calibration import prices,contracts,weights
import duckdb
import numpy as np


def demonstrate():
    db = duckdb.connect(config={'threads':1})
    compiler = ScalarCompiler()
    area = BASE/digest_key(signature())
    fit_rows = read(db,fit_reader('201001'))
    targets = read(db,score_reader('201001'))
    # Apply perturbations to an in-memory score copy only.
    disturbed = targets.copy()
    disturbed['mid'] += 17
    first = '2010-01-04'
    for engine in ENGINES:
        saved = load(area/engine/(first+'.json.gz'))
        inputs = fit_rows[fit_rows.d==first]
        replay = fit(inputs.copy(),engine,compiler)
        np.testing.assert_allclose(replay['params'],saved['params'],rtol=0,atol=1e-10)
        for a,b in zip(saved['starts'],replay['starts']):
            assert (a['exit'],a['actual'],a['requests'])==(b['exit'],b['actual'],b['requests'])
            np.testing.assert_allclose(a['params'],b['params'],rtol=0,atol=1e-10)
        changed = evaluate(disturbed[disturbed.d==first],replay['params'],engine,compiler)
        np.testing.assert_allclose(changed['predictions'],saved['score']['predictions'],atol=1e-9,rtol=0)
        assert changed['absolute']!=saved['score']['absolute']
        strict = []
        for s in saved['starts']:
            result,_ = prices(contracts(inputs),s['params'],'tight',compiler)
            error = result-inputs.mid.to_numpy()
            loss = float(np.linalg.norm(error*np.sqrt(weights(inputs.ask.to_numpy()-inputs.bid.to_numpy()))))
            strict.append(abs(loss-s['loss']))
        transfer = evaluate(targets[targets.d=='2010-01-05'],saved['params'],engine,compiler)
        print(engine,'score perturbation passed, strict gaps',strict,'transfer',transfer['status'],
              transfer.get('priced',0),flush=True)
        save(area/'pilot'/(engine+'.json.gz'),dict(date=first,engine=engine,strict_gaps=strict,
             perturbation=17,transfer_date='2010-01-05',transfer=transfer,source=saved['inputs']))


if __name__=='__main__':
    demonstrate()
