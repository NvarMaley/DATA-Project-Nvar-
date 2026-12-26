"""Deterministic stage 11 training and replay. OpenAI Codex assisted."""
from dataclasses import asdict
import os
import numpy as np
from .mlp_design import (Scaler, Trial, check_development, fit_scaler, network,
                         normalised_target, paired_rows, nested_groups)


def prepare(train, validation, fraction=1.):
    frames = (train, validation)
    rows = [paired_rows(f['X'], f['group'], f['pair'], f['split']) for f in frames]
    check_development(*rows)
    if fraction not in (.25, .5, 1.):
        raise ValueError('Unknown training fraction')
    for block, frame in zip(rows, frames):
        flags = np.asarray(frame['valid'])
        if flags.dtype.kind != 'b' or flags.shape != (len(frame['pair']),2):
            raise ValueError('Missing pair validity')
        keep = np.repeat(flags.all(axis=1), 2)
        if block['split']=='train' and fraction != 1.:
            keep &= np.isin(block['group'], nested_groups(block['group'])[fraction])
        if not keep.any() or frame['price'].shape != flags.shape:
            raise ValueError('Missing training or validation prices')
        for name in ('X','side','group','pair'):
            block[name] = block[name][keep]
        block['price'] = frame['price'].ravel()[keep]
    return rows


def fit_trial(train, validation, trial, *, rehearsal=False):
    """Run one registered model, keeping the earliest minimum validation loss."""
    import keras
    if not isinstance(trial, Trial) or trial.kind not in ('direct','residual'):
        raise ValueError('Expected a direct or residual trial')
    fit, val = prepare(train, validation, trial.fraction)
    residual = trial.kind == 'residual'
    scaler = fit_scaler(fit['X'], fit['side'])
    def transform(row):
        return (scaler.transform(row['X'], row['side']),
                normalised_target(row['X'], row['side'], row['price'], residual)[:,None])
    x, y = transform(fit)
    vx, vy = transform(val)
    keras.backend.clear_session()
    keras.utils.set_random_seed(trial.seed)
    model = keras.Sequential([keras.Input(shape=(10,), dtype='float64')])
    for i in range(trial.depth+1):
        last = i == trial.depth
        model.add(keras.layers.Dense(1 if last else trial.width, dtype='float64',
                  activation='linear' if last else trial.activation,
                  kernel_initializer=keras.initializers.GlorotUniform(seed=trial.seed+i)))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=trial.rate), loss='mse')
    rng = np.random.default_rng(trial.seed)
    best, best_epoch, weights = np.inf, 0, None
    history = []
    for epoch in range(1, (3 if rehearsal else trial.max_epochs)+1):
        order = rng.permutation(len(x))
        for start in range(0,len(order),trial.batch_size):
            idx = order[start:start+trial.batch_size]
            model.train_on_batch(x[idx], y[idx])
        def mse(a, b):
            pred = np.concatenate([model(a[i:i+2048], training=False).numpy()
                                   for i in range(0,len(a),2048)])
            return float(np.mean((pred-b)**2))
        loss, validation_loss = mse(x,y), mse(vx,vy)
        if not np.isfinite([loss, validation_loss]).all():
            raise ArithmeticError('Nonfinite training history')
        history.append((epoch, loss, validation_loss))
        if os.environ.get('SPX_TRIAL_PROGRESS')=='1':
            print('epoch', trial.id, epoch, flush=True)
        if validation_loss < best:
            best, best_epoch, weights = validation_loss, epoch, model.get_weights()
        if epoch - best_epoch >= trial.patience:
            break
    model.set_weights(weights)
    layers = list(zip(weights[::2], weights[1::2]))
    price, delta = network(val['X'], val['side'], scaler, layers, trial.activation, residual)
    np.testing.assert_allclose(model(vx).numpy()[:,0],
                               normalised_target(val['X'], val['side'], price, residual),
                               atol=1e-10, rtol=1e-10)
    return dict(trial=trial, scaler=scaler, layers=layers, history=np.asarray(history),
                best_epoch=best_epoch, rehearsal=rehearsal,
                price_mae=float(np.mean(abs(price-val['price']))))


def save_trial(path, result):
    """Store the restored inference weights without Python object serialisation."""
    import json
    arrays = {f'{name}{i}':a for i, layer in enumerate(result['layers'])
              for name, a in zip(('w','b'), layer)}
    with open(path, 'xb') as stream:
        np.savez_compressed(stream, **arrays, center=result['scaler'].center,
                            scale=result['scaler'].scale, history=result['history'],
                            best_epoch=result['best_epoch'], rehearsal=result['rehearsal'],
                            config=json.dumps(asdict(result['trial']), sort_keys=True))
        stream.flush()
        os.fsync(stream.fileno())


def reload_trial(path):
    import json
    with np.load(path, allow_pickle=False) as data:
        trial = Trial(**json.loads(str(data['config'])))
        scale = Scaler(data['center'], data['scale'])
        layers = [(data[f'w{i}'],data[f'b{i}']) for i in range(trial.depth+1)]
    def predict(X, side='C'):
        return network(X, side, scale, layers, trial.activation, trial.kind=='residual')
    return predict
