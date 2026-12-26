"""Registered two-step stage 11 allocation. OpenAI Codex assisted."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import perf_counter
import numpy as np

from .mlp_design import candidate_grid, residual_grid, complete_grid, select_trial
from .mlp_fit import fit_trial, prepare, reload_trial, save_trial


def _run(train, validation, directory, rehearsal, fit, trial):
    sample = prepare(train, validation)[1]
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
    return row


def schedule(train, validation, directory, *, rehearsal, fit=fit_trial, workers=1):
    """Write each checkpoint once. Never admit a rehearsal to scientific selection."""
    if type(rehearsal) is not bool:
        raise ValueError('Specify the experiment mode')
    rows = []
    if type(workers) is not int or not 1 <= workers <= 10:
        raise ValueError('Expected one to ten workers')
    prepare(train, validation)
    if not rehearsal:
        for frame, groups in ((train,2800),(validation,600)):
            if len(np.unique(frame['group']))!=groups or len(frame['pair'])!=groups*16:
                raise ValueError('Complete development groups required')
    directory.mkdir(exist_ok=False, parents=True)


    def phase(trials):
        if workers == 1:
            for trial in trials:
                rows.append(_run(train, validation, directory, rehearsal, fit, trial))
            return
        # Spawn isolates Keras seeds. Gather in protocol order regardless of finish time.
        with ProcessPoolExecutor(min(workers, len(trials)), mp_context=get_context('spawn')) as pool:
            futures = [pool.submit(_run, train, validation, directory, rehearsal, fit, trial)
                       for trial in trials]
            rows.extend(future.result() for future in futures)

    phase((*candidate_grid(), *residual_grid()))
    direct = select_trial(rows, 'direct')['id']
    residual = select_trial(rows, 'residual')['id']
    phase([trial for trial in complete_grid(direct, residual) if trial.use != 'screen'])
    rows.sort(key=lambda row: row['id'])
    if [r['id'] for r in rows] != list(range(1,20)):
        raise ValueError('Trial ledger incomplete')
    return rows, None if rehearsal else select_trial(rows)['id']
