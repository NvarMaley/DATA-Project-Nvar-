"""Paired hedge inference across prespecified dates. OpenAI Codex assisted.

The compact release retains every path loss, fee and paired contrast draw.
Only the full merge needs the original job archives. No repricing here.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from gp_core import EXT, digest, encode, local

OUT = EXT/'evidence/17b'
POLICIES = ('scalar', 'guarded', 'mlp', 'projection1', 'projection2')
# Masks are explicit. Every contrast is first minus second, even for fees.
SAMPLES = {
    'primary': ((1, 2), ((2, 1),)),
    'classical': ((0, 2), ((2, 0),)),
    'three': ((0, 1, 2), ((2, 1), (2, 0), (1, 0))),
    'four': ((0, 1, 2, 3), ((2, 1), (2, 3), (3, 0))),
    'bumps': ((0, 1, 2, 3, 4), ((2, 3), (2, 4), (3, 4))),
}
METRICS = ('ES95', 'ES99', 'Mean', 'Fees')
DRAWS = 2000
MIN_STREAM = 9000
TABLES = ('policies', 'contrasts', 'groups', 'omissions', 'reversals')
N_PAIRS = sum(len(pairs) for _, pairs in SAMPLES.values())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def estimates(loss, fees):
    """One row per method. Loss signs are preserved, including negative tails."""
    n = loss.shape[1]
    if not n:
        return np.full((len(loss), len(METRICS)), np.nan)
    order = np.sort(loss, axis=1)[:, ::-1]
    values = []
    for divisor in (20, 100):
        k, r = divmod(n, divisor)
        values.append((order[:, :k].sum(1) + order[:, k]*(r/divisor))/(n/divisor))
    return np.column_stack([*values, loss.mean(1), fees.mean(1)])


def tails_by_count(x, order, counts):
    """Exact empirical ES of a resample from the multiplicities of sorted losses.

    Read only a prefix when it contains the full 5% tail. In the rare case
    of insufficient mass, use the full order. This preserves fractional ties.
    """
    n = len(order)
    top = order[:min(n, n//10 + 32)]
    freq = counts[:, top]
    if (20*freq.sum(1) < n).any():
        top = order
        freq = counts[:, top]
    before = freq.cumsum(axis=1, dtype=np.int32) - freq
    values = []
    for scale in (20, 100):
        # Integer tail units prevent rounding a fractional boundary away.
        units = np.minimum(freq*scale, np.maximum(n - before*scale, 0))
        values.append((units*x[top]).sum(1)/n)
    return np.column_stack(values)


def resampled(loss, fees, sizes, index, reps=DRAWS, batch=16):
    """Shared random indices for all policies, separately drawn in each stream."""
    n = loss.shape[1]
    require(loss.shape == fees.shape and n == sum(sizes) and min(sizes) > 0
            and np.isfinite(loss).all() and np.isfinite(fees).all(), 'Bootstrap support')
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([571072, index])))
    order = np.argsort(-loss, axis=1, kind='stable')
    result = np.empty((reps, len(loss), len(METRICS)))
    means = np.concatenate([loss, fees], axis=0).T.copy()
    offsets = np.cumsum([0, *sizes[:-1]])
    for start in range(0, reps, batch):
        b = min(batch, reps-start)
        # Draw in replicate-major, stream-minor order, independent of batch size.
        indices = np.empty((b, n), dtype=np.int64)
        for row in indices:
            for offset, length in zip(offsets, sizes):
                row[offset:offset+length] = offset + rng.integers(length, size=length)
        indices += n*np.arange(b)[:, None]
        counts = np.bincount(indices.ravel(), minlength=b*n).reshape(b, n).astype(np.int32)
        sample = result[start:start+b]
        for k in range(len(loss)):
            sample[:, k, :2] = tails_by_count(loss[k], order[k], counts)
        sample[:, :, 2:] = ((counts.astype(float) @ means)/n).reshape(b, 2, len(loss)).transpose(0, 2, 1)
    return result


def masks(loss):
    return {name: np.isfinite(loss[list(ids)]).all(0) for name, (ids, _) in SAMPLES.items()}


def stream_sizes(mask):
    return tuple(int(v) for v in mask.reshape(3, -1).sum(1))


def bootstrap(loss, fees, index, status, reps=DRAWS, minimum=MIN_STREAM):
    """Reuse draws only for identical masks. Empty or thin samples have no intervals."""
    out = np.full((reps, N_PAIRS, len(METRICS)), np.nan)
    if status != 'ok':
        return out
    groups = {}
    offset = 0
    for name, mask in masks(loss).items():
        _, pairs = SAMPLES[name]
        if min(stream_sizes(mask)) >= minimum:
            entry = groups.setdefault(mask.tobytes(), (mask, []))
            entry[1].extend((offset+i, a, b) for i, (a, b) in enumerate(pairs))
        offset += len(pairs)
    for mask, pairs in groups.values():
        ids = sorted({k for _, a, b in pairs for k in (a, b)})
        x = resampled(loss[ids][:, mask], fees[ids][:, mask], stream_sizes(mask), index, reps)
        for i, a, b in pairs:
            out[:, i] = x[:, ids.index(a)] - x[:, ids.index(b)]
    return out


def detail(entry, index, loss, fees, status, draws):
    require(loss.shape == fees.shape == (5, 30000) and not np.isinf(loss).any()
            and not np.isinf(fees).any() and np.array_equal(np.isnan(loss), np.isnan(fees))
            and (fees[np.isfinite(fees)] >= 0).all(), 'Invalid loss or fee ledger')
    require(draws.shape == (DRAWS, N_PAIRS, len(METRICS)), 'Bootstrap dimensions')
    base = dict(index=index, date=entry['date'], group=entry['group'], size=entry['size'], status=status)
    policies, effects = [], []
    offset = 0
    for name, mask in masks(loss).items():
        ids, pairs = SAMPLES[name]
        sizes = stream_sizes(mask)
        infer = min(sizes) >= MIN_STREAM and status == 'ok'
        common = dict(**base, sample=name, matched=sum(sizes), n0=sizes[0], n1=sizes[1], n2=sizes[2],
                      thin=min(sizes)<MIN_STREAM, infer=infer)
        point = estimates(loss[:, mask], fees[:, mask])
        for k in ids:
            policies.append(dict(**common, policy=POLICIES[k], available=int(np.isfinite(loss[k]).sum()),
                                 **dict(zip(METRICS, point[k]))))
        for a, b in pairs:
            delta = point[a]-point[b]
            for m, metric in enumerate(METRICS):
                sample = draws[:, offset, m]
                require(np.isfinite(sample).all() if infer else np.isnan(sample).all(), 'Inference gate')
                lo, hi = np.quantile(sample, [.025, .975]) if infer else (np.nan, np.nan)
                effects.append(dict(**common, pair=offset, metric=metric, first=POLICIES[a],
                                    reference=POLICIES[b], gap=delta[m], low=lo, high=hi))
            offset += 1
    return policies, effects


def summarise(effects, draws):
    """Combine draws by replicate across independent dates, without pooling paths."""
    groups, omissions, reversals = [], [], []
    keys = ['group', 'sample', 'pair', 'first', 'reference', 'metric']
    for label, frame in effects.groupby(keys, sort=False):
        info = dict(zip(keys, label))
        require(len(frame)==10 and frame.date.is_unique, 'Incomplete date panel')
        valid = frame.gap.notna() & frame.status.eq('ok')
        data = frame[valid]
        y = data.gap.to_numpy()
        n = len(data)
        complete = n == 10
        infer = complete and bool(frame.infer.all())
        w = data['size'].to_numpy(float)
        lo = hi = wlo = whi = np.nan
        if infer:
            boot = draws[data['index'].to_numpy(), :, info['pair'], METRICS.index(info['metric'])]
            lo, hi = np.quantile(boot.mean(0), [.025, .975])
            wlo, whi = np.quantile(np.average(boot, axis=0, weights=w), [.025, .975])
        groups.append(dict(**info, dates=n, thin=int(data.thin.sum()), infer=infer,
                           negative=int((y<0).sum()), positive=int((y>0).sum()), ties=int((y==0).sum()),
                           median=np.median(y) if n else np.nan, minimum=y.min() if n else np.nan,
                           maximum=y.max() if n else np.nan, mean=y.mean() if complete else np.nan,
                           low=lo, high=hi, size_weighted=np.average(y, weights=w) if complete else np.nan,
                           weighted_low=wlo, weighted_high=whi))
        if info['metric'] != 'ES95':
            continue
        for unit, values in [('date', frame.date), ('year', frame.date.str[:4])]:
            for left in values.unique():
                keep = values.ne(left)
                retained = frame[valid & keep]
                omissions.append(dict(**info, unit=unit, omitted=left, scheduled=int(keep.sum()),
                                      dates=len(retained), mean=retained.gap.mean()
                                      if len(retained)==keep.sum() and len(retained) else np.nan))
    four = effects.query("sample=='four' and metric=='ES95'")
    for date, frame in four.groupby('date', sort=False):
        a, b = [frame.loc[frame['first'].eq('mlp') & frame.reference.eq(ref), 'gap'].item()
                for ref in ('guarded','projection1')]
        ok = frame.status.eq('ok').all() and np.isfinite([a, b]).all()
        reversals.append(dict(date=date, group=frame.group.iloc[0], matched=frame.matched.iloc[0],
                              thin=frame.thin.iloc[0], guarded_gap=a, projection_gap=b,
                              reversal=bool(np.sign(a)*np.sign(b)<0) if ok else None))
    return tuple(pd.DataFrame(rows) for rows in (groups, omissions, reversals))


def load_date(args):
    """Validate the 120 signed-off blocks for one selected date; never fit models."""
    import hedge17b as worker
    folder, index, sha, entry = args
    require(tuple(worker.POLICIES)==POLICIES, 'Policy order')
    loss = np.empty((5, 30000))
    fees = np.empty_like(loss)
    rows = []
    for j in range(120):
        job = index*120+j
        path = folder/'jobs'/f'{job:04d}.npz'
        before = digest(path)
        info = worker.verify(path, job, sha)
        stream, block = divmod(j, 40)
        seed = 571100+3*index+stream
        require(info['date']==entry['date'] and info['seed']==seed==entry['seeds'][stream],
                'Selected block identity')
        ok = info['status']=='ok'
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z['path'], block*250+np.arange(250))
            cut = slice(250*j, 250*(j+1))
            loss[:, cut], fees[:, cut] = z['loss'], z['fees']
            flags = z['flags']
            bump = z['bump_diff']
            paired = np.isfinite(bump)
            require(np.isfinite(z['error']).all() and np.max(np.abs(z['error']))<=1e-6,
                    'Cash discrepancy')
            row = dict(job=job, date=entry['date'], group=entry['group'], stream=stream, seed=seed,
                       sha256=before, seconds=info['seconds'], status=info['status'],
                       compiler=info['compiler'], compile_seconds=info['compile_seconds'],
                       environment=encode(info['environment']).decode(),
                       premium=float(z['premium']), decisions=7500 if ok else 0,
                       cash_error=float(np.max(np.abs(z['error']))),
                       outside=int(z['outside'].sum()) if ok else 0, zero=int(z['zero'].sum()) if ok else 0,
                       fallback=int(z['fallback'].sum()) if ok else 0, paired_bumps=int(paired.sum()),
                       bump_max=float(bump[paired].max()) if paired.any() else np.nan)
            for k, policy in enumerate(POLICIES):
                row[policy+'_available'] = int(np.isfinite(loss[k, cut]).sum())
                row[policy+'_retried'] = int((flags[k]==1).sum()) if ok else 0
                row[policy+'_rejected'] = int((flags[k]==2).sum()) if ok else 0
            rows.append(row)
        require(before==digest(path), 'Block changed during assembly')
    status = date_status(pd.DataFrame(rows))
    return index, loss, fees, status, rows


def date_status(blocks):
    flags = set(blocks.status)
    require(flags <= {'ok','invalid_premium','simulation_failure'} and len(blocks)==120, 'Date status')
    if 'invalid_premium' in flags:
        require(len(flags)==1 and blocks.premium.isna().all(), 'Inconsistent initial premium')
        return 'invalid_premium'
    require(np.isfinite(blocks.premium).all(), 'Nonfinite initial premium')
    np.testing.assert_allclose(blocks.premium, blocks.premium.iloc[0], rtol=1e-11, atol=1e-9)
    return 'simulation_failure' if 'simulation_failure' in flags else 'ok'


def reconcile(gate, blocks, records):
    require(len(records)==30 and blocks.job.tolist()==list(range(3600)) and
            blocks.sha256.nunique()==3600 and blocks.sha256.str.fullmatch('[a-f0-9]{64}').all(),
            'Block inventory')
    require((blocks.decisions==blocks.status.eq('ok').astype(int)*7500).all(), 'State denominator')
    for col in ('outside', 'zero', 'fallback', 'paired_bumps'):
        require(blocks[col].between(0, blocks.decisions).all(), 'Invalid state count '+col)
    require(blocks.cash_error.between(0, 1e-6).all() and blocks.seconds.ge(0).all()
            and np.isfinite(blocks.seconds).all(), 'Invalid block diagnostics')
    policies, gaps, samples = [], [], []
    for index, (entry, record) in enumerate(zip(gate['dates'], records, strict=True)):
        part = blocks.iloc[index*120:(index+1)*120]
        require(part.date.eq(entry['date']).all() and part.group.eq(entry['group']).all(), 'Calendar mismatch')
        np.testing.assert_array_equal(part.stream, np.repeat(np.arange(3), 40))
        np.testing.assert_array_equal(part.seed, np.repeat(entry['seeds'], 40))
        status = date_status(part)
        loss, fees, draws = record
        for k, name in enumerate(POLICIES):
            retries = part[name+'_retried']
            failed = part[name+'_rejected']
            require((retries>=0).all() and (failed>=0).all() and
                    (retries+failed<=part.decisions).all(), 'Invalid solver flags')
            np.testing.assert_array_equal(part[name+'_available'], np.isfinite(loss[k]).reshape(120, 250).sum(1))
        require((part.loc[part.status!='ok', [p+'_available' for p in POLICIES]]==0).all().all(),
                'Failed block has usable losses')
        a, b = detail(entry, index, loss, fees, status, draws)
        policies.extend(a)
        gaps.extend(b)
        samples.append(draws)
    effects = pd.DataFrame(gaps)
    tables = (pd.DataFrame(policies), effects, *summarise(effects, np.stack(samples)))
    return dict(zip(TABLES, tables))


def archives(folder, gate, sha, workers):
    """Require a full inventory before preparing any reported comparison."""
    expected = {f'{j:04d}.npz' for j in range(3600)}
    require({p.name for p in (folder/'jobs').glob('*.npz')}==expected, 'Expected 3,600 blocks')
    args = [(folder, i, sha, e) for i, e in enumerate(gate['dates'])]
    with ProcessPoolExecutor(workers) as pool:
        loaded = list(pool.map(load_date, args))
        blocks = pd.DataFrame([row for _, _, _, _, rows in loaded for row in rows])
        futures = [pool.submit(bootstrap, x, f, i, s) for i, x, f, s, _ in loaded]
        records = [(x, f, task.result()) for (_, x, f, _, _), task in zip(loaded, futures, strict=True)]
    return blocks, records


def filenames():
    return {'blocks.csv', *(k+'.csv' for k in TABLES), *(f'date_{i:02d}.npz' for i in range(30))}


def release(folder, sha, blocks, records, tables):
    result = folder/'result'
    require(not result.exists(), 'Use --verify or another directory')
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        target = Path(tmp)/'result'
        target.mkdir()
        blocks.to_csv(target/'blocks.csv', index=False)
        for name, data in tables.items():
            data.to_csv(target/(name+'.csv'), index=False)
        for i, (loss, fees, draws) in enumerate(records):
            np.savez_compressed(target/f'date_{i:02d}.npz', loss=loss, fees=fees, draws=draws)
        files = {name:digest(target/name) for name in sorted(filenames())}
        require(digest(folder/'gate.json')==sha, 'Gate changed')
        receipt = dict(stage='17b', gate=sha, jobs=3600, replicates=DRAWS, files=files)
        (target/'complete.json').write_bytes(encode(receipt))
        target.rename(result)


def released(folder, sha):
    target = folder/'result'
    receipt = json.loads((target/'complete.json').read_text())
    require(receipt['stage']=='17b' and receipt['gate']==sha and receipt['jobs']==3600
            and receipt['replicates']==DRAWS and set(receipt['files'])==filenames(), 'Release mismatch')
    for name, value in receipt['files'].items():
        path = target/name
        require(not path.is_symlink() and digest(path)==value, 'Evidence mismatch '+name)
    records = []
    for i in range(30):
        with np.load(target/f'date_{i:02d}.npz', allow_pickle=False) as z:
            records.append((z['loss'], z['fees'], z['draws']))
    return pd.read_csv(target/'blocks.csv', float_precision='round_trip'), records


def review(folder=OUT, full=False, workers=1):
    """Check the public tables from saved draws, or reaggregate every source block."""
    import select17b
    folder = Path(folder)
    gate = select17b.verify(folder, full=full)
    sha = digest(folder/'gate.json')
    blocks, records = released(folder, sha)
    if full:
        original, raw = archives(folder, gate, sha, workers)
        pd.testing.assert_frame_equal(blocks, original, check_dtype=False)
        for stored, rebuilt in zip(records, raw, strict=True):
            for left, right in zip(stored, rebuilt, strict=True):
                np.testing.assert_allclose(left, right, rtol=1e-11, atol=1e-7)
    tables = reconcile(gate, blocks, records)
    for name, table in tables.items():
        csv = pd.read_csv(folder/'result'/(name+'.csv'), float_precision='round_trip')
        pd.testing.assert_frame_equal(csv, table, check_dtype=False, rtol=1e-11, atol=1e-7)
    return gate, blocks, tables


def main():
    import select17b
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    folder = local(args.out)
    require(args.workers >= 1, 'At least one worker required')
    if args.verify:
        review(folder, full=True, workers=args.workers)
    else:
        gate = select17b.verify(folder, full=True)
        sha = digest(folder/'gate.json')
        blocks, records = archives(folder, gate, sha, args.workers)
        tables = reconcile(gate, blocks, records)
        release(folder, sha, blocks, records, tables)
        review(folder)
    print('Verified 17b', digest(folder/'result/complete.json'))


if __name__=='__main__':
    main()
