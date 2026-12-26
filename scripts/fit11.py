"""One registered development fit per isolated CPU process. OpenAI Codex assisted."""
import os
from pathlib import Path
import json
import argparse
import numpy as np
from spxv2.mlp_design import candidate_grid, residual_grid, complete_grid
from spxv2.mlp_fit import fit_trial, save_trial, reload_trial, prepare


def run(folder, trial):
    import keras
    keras.config.set_floatx('float64')
    def load(split):
        with np.load(folder/(split+'.npz'), allow_pickle=False) as data:
            return dict({key:data[key] for key in ('X','pair','group','valid','price')},split=split)
    train, validation = load('train'), load('validation')
    for frame, size in ((train,2800),(validation,600)):
        if len(frame['pair'])!=size*16 or len(np.unique(frame['group']))!=size:
            raise ValueError('Incomplete development frame')
    result = fit_trial(train, validation, trial)
    temp = folder/f'{trial.id:02d}.pending'
    save_trial(temp, result)
    sample = prepare(train, validation)[1]
    price, delta = reload_trial(temp)(sample['X'], sample['side'])
    if not np.isfinite(delta).all():
        raise ArithmeticError('Invalid validation hedge')
    np.testing.assert_allclose(np.mean(abs(price-sample['price'])), result['price_mae'],
                               atol=1e-12, rtol=1e-12)
    os.link(temp, temp.with_suffix('.npz'))
    temp.unlink()
    print(json.dumps(dict(id=trial.id, epochs=len(result['history']),
                          best=result['best_epoch'], price_mae=result['price_mae'])),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('number',type=int)
    parser.add_argument('--screen',type=int,nargs=2)
    args=parser.parse_args()
    trials = complete_grid(*args.screen) if args.screen else (*candidate_grid(),*residual_grid())
    allowed = [t for t in trials if t.id==args.number and (t.use!='screen')==bool(args.screen)]
    if len(allowed)!=1:
        raise ValueError('Trial not in this phase')
    run(Path.cwd(),allowed[0])
