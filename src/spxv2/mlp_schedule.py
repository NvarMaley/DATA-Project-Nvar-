"""Registered two-step stage 11 allocation. OpenAI Codex assisted."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import perf_counter, time
from uuid import uuid4
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import numpy as np

from .mlp_receipts import fingerprint, record, restore
from .mlp_design import candidate_grid, residual_grid, complete_grid, select_trial
from .mlp_fit import fit_trial, prepare, reload_trial, save_trial


def _run(train, validation, directory, rehearsal, fit, trial, proof):
    receipt = directory / f'{trial.id:02d}.json'
    if receipt.exists():
        return restore(receipt, trial, proof, rehearsal)
    sample = prepare(train, validation)[1]
    start = perf_counter()
    row = dict(id=trial.id, trial=trial, split='validation', rehearsal=rehearsal)
    try:
        result = fit(train, validation, trial, rehearsal=rehearsal)
        row['fit_seconds'] = perf_counter()-start
        if result['trial'] != trial or result['rehearsal'] is not rehearsal:
            raise ValueError('Experiment mode or trial changed')
        checkpoint = directory / f'{trial.id:02d}.npz'
        with TemporaryDirectory(dir=directory) as staging:
            temporary = Path(staging) / checkpoint.name
            save_trial(temporary, result)
            predict = reload_trial(temporary)
            if checkpoint.exists():
                # Only recover a pre-receipt interruption if the new weights match exactly.
                if checkpoint.read_bytes() != temporary.read_bytes():
                    raise ValueError('Unverified checkpoint differs from regenerated fit')
            else:
                os.link(temporary, checkpoint)
        price, delta = predict(sample['X'], sample['side'])
        if not np.isfinite(delta).all():
            raise ArithmeticError('Nonfinite checkpoint delta')
        error = float(np.mean(abs(price-sample['price'])))
        np.testing.assert_allclose(error,result['price_mae'],rtol=1e-12,atol=1e-12)
        row.update(status='ok', price_mae=error, best_epoch=result['best_epoch'],
                   epochs=len(result['history']))
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        row.setdefault('fit_seconds', perf_counter()-start)
        row.update(status='failed', reason=str(exc), price_mae=None)
    row['seconds'] = perf_counter()-start
    record(receipt, row, proof)
    return row


def schedule(train, validation, directory, *, rehearsal, fit=fit_trial, workers=1, resume=False):
    """Write each checkpoint once. Never admit a rehearsal to scientific selection."""
    if type(rehearsal) is not bool:
        raise ValueError('Specify the experiment mode')
    rows = []
    started = perf_counter()
    if type(workers) is not int or not 1 <= workers <= 10:
        raise ValueError('Expected one to ten workers')
    prepare(train, validation)
    if not rehearsal:
        for frame, groups in ((train,2800),(validation,600)):
            if len(np.unique(frame['group']))!=groups or len(frame['pair'])!=groups*16:
                raise ValueError('Complete development groups required')
    if type(resume) is not bool:
        raise ValueError('Specify resume mode')
    proof = fingerprint(train, validation, rehearsal, fit)
    marker = directory / 'inputs.sha256'
    if resume:
        if marker.read_text().strip() != proof:
            raise ValueError('Development inputs, mode or code changed')
    else:
        directory.mkdir(exist_ok=False, parents=True)
        marker.write_text(proof+'\n')


    def phase(trials):
        if workers == 1:
            for trial in trials:
                rows.append(_run(train, validation, directory, rehearsal, fit, trial, proof))
            return
        # Spawn isolates Keras seeds. Gather in protocol order regardless of finish time.
        with ProcessPoolExecutor(min(workers, len(trials)), mp_context=get_context('spawn')) as pool:
            futures = [pool.submit(_run, train, validation, directory, rehearsal, fit, trial, proof)
                       for trial in trials]
            rows.extend(future.result() for future in futures)

    attempts = directory / 'attempts'
    attempts.mkdir(exist_ok=True)
    report = attempts / (uuid4().hex + '.json')
    prior = sorted(p.stem for p in directory.glob('[0-9][0-9].json'))
    details = dict(started_unix=time(), workers=workers, rehearsal=rehearsal,
                   resume=resume, existing=prior, proof=proof, status='running')

    def publish():
        temp = report.with_suffix('.pending')
        with temp.open('w') as stream:
            json.dump(details, stream, allow_nan=False, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(report)

    publish()
    try:
        phase((*candidate_grid(), *residual_grid()))
        direct = select_trial(rows, 'direct')['id']
        residual = select_trial(rows, 'residual')['id']
        phase([trial for trial in complete_grid(direct, residual) if trial.use != 'screen'])
        rows.sort(key=lambda row: row['id'])
        if [r['id'] for r in rows] != list(range(1,20)):
            raise ValueError('Trial ledger incomplete')
        winner = None if rehearsal else select_trial(rows)['id']
        details.update(status='complete', selected=winner,
                       fresh_schedule=not resume and not prior,
                       failed=[row['id'] for row in rows if row['status']=='failed'])
        return rows, winner
    except BaseException as error:
        details.update(status='interrupted', exception=type(error).__name__)
        raise
    finally:
        details.update(elapsed_seconds=perf_counter()-started,
                       receipts=len(list(directory.glob('[0-9][0-9].json'))))
        publish()
