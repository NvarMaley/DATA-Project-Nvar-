"""Registered two-step stage 11 allocation. OpenAI Codex assisted."""
from time import perf_counter
import numpy as np

from .mlp_design import candidate_grid, residual_grid, complete_grid, select_trial
from .mlp_fit import fit_trial, prepare, reload_trial, save_trial


def schedule(train, validation, directory, *, rehearsal, fit=fit_trial):
    """Write each checkpoint once. Never admit a rehearsal to scientific selection."""
    if type(rehearsal) is not bool:
        raise ValueError('Specify the experiment mode')
    rows = []
    sample = prepare(train, validation)[1]
    if not rehearsal:
        for frame, groups in ((train,2800),(validation,600)):
            if len(np.unique(frame['group']))!=groups or len(frame['pair'])!=groups*16:
                raise ValueError('Complete development groups required')
    directory.mkdir(exist_ok=False, parents=True)

    def run(trial):
        start = perf_counter()
        row = dict(id=trial.id, trial=trial, split='validation', rehearsal=rehearsal)
        try:
            result = fit(train, validation, trial, rehearsal=rehearsal)
            if result['trial'] != trial or result['rehearsal'] is not rehearsal:
                raise ValueError('Experiment mode or trial changed')
            checkpoint = directory / f'{trial.id:02d}.npz'
            save_trial(checkpoint, result)
            predict = reload_trial(checkpoint)
            price, delta = predict(sample['X'], sample['side'])
            if not np.isfinite(delta).all():
                raise ArithmeticError('Nonfinite checkpoint delta')
            error = float(np.mean(abs(price-sample['price'])))
            np.testing.assert_allclose(error,result['price_mae'],rtol=1e-12,atol=1e-12)
            row.update(status='ok', price_mae=error, best_epoch=result['best_epoch'],
                       epochs=len(result['history']))
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            row.update(status='failed', reason=str(exc), price_mae=None)
        row['seconds'] = perf_counter()-start
        rows.append(row)

    for trial in (*candidate_grid(), *residual_grid()):
        run(trial)
    direct = select_trial(rows, 'direct')['id']
    residual = select_trial(rows, 'residual')['id']
    for trial in complete_grid(direct, residual):
        if trial.use != 'screen':
            run(trial)
    rows.sort(key=lambda row: row['id'])
    if [r['id'] for r in rows] != list(range(1,20)):
        raise ValueError('Trial ledger incomplete')
    return rows, None if rehearsal else select_trial(rows)['id']
