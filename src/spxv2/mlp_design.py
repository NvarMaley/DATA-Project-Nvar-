"""Stage 11 development controls. OpenAI Codex assisted.

Only synthetic development fixtures enter these stateless routines. All layer
weights are input-by-output; a row contains one option side and one price.
"""
from dataclasses import dataclass, replace
from itertools import product
import json

import numpy as np
from scipy.special import expit, ndtr

from .stage import ROOT

CFG = json.loads((ROOT/'config/acceptance.json').read_text())
TRAIN = CFG['training']
SEEDS = tuple(CFG['seeds']['mlp'])
ECONOMIC = ('spot', 'strike', 'T', 'r', 'q', 'v0', 'kappa', 'theta', 'xi', 'rho')
FEATURES = ('log_KS', *ECONOMIC[2:], 'side')
BUMPS = (1e-4, 5e-5, 1e-5, 2e-6)
ADAM = dict(beta_1=.9, beta_2=.999, epsilon=1e-7)


def _matrix(rows):
    x = np.asarray(rows, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(ECONOMIC) or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected a nonempty finite n by 10 economic matrix')
    if np.any(x[:, :3] <= 0) or np.any(x[:,5] < 0):
        raise ValueError('Expected positive spot, strike, maturity and nonnegative variance')
    return x


def _sign(side, size):
    a = np.broadcast_to(np.asarray(side), (size,))
    if a.dtype.kind in 'USO':
        if not np.isin(a, ['C', 'P']).all():
            raise ValueError('Use C/P for contract sides')
        return np.where(a == 'C', 1., -1.)
    if a.dtype.kind not in 'fiu' or not np.isin(a, [1, -1]).all():
        raise ValueError('Use +1 for calls or -1 for puts')
    return a.astype(float)


def features(X, side='C'):
    """Physical input order is ECONOMIC. No clipping at the training boundaries."""
    x = _matrix(X)
    return np.column_stack((np.log(x[:, 1]/x[:, 0]), x[:, 2:], _sign(side, len(x))))


def anchor(X, side='C'):
    """Black–Scholes price in index points and fixed-strike delta at sigma=sqrt(v0)."""
    x = _matrix(X)
    spot, strike, t, rate, carry, var = x[:, :6].T
    cp = _sign(side, len(x))
    deviation = np.sqrt(var*t)
    # At zero variance use the deterministic forward payoff and the midpoint delta at the kink.
    numerator = np.log(spot/strike)+(rate-carry+.5*var)*t
    d1 = np.divide(numerator, deviation, out=np.zeros_like(deviation), where=deviation>0)
    zero = deviation==0
    d1[zero & (numerator>0)] = np.inf
    d1[zero & (numerator<0)] = -np.inf
    delta = cp*np.exp(-carry*t)*ndtr(cp*d1)
    price = spot*delta-cp*strike*np.exp(-rate*t)*ndtr(cp*(d1-deviation))
    return price, delta


def normalised_target(X, side, price, residual=False):
    x = _matrix(X)
    y = np.asarray(price, dtype=float)
    if y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError('Expected one finite option price per side')
    _sign(side, len(x))
    if residual:
        y = y-anchor(x, side)[0]
    return y/x[:, 0]


@dataclass(frozen=True)
class Scaler:
    center: np.ndarray
    scale: np.ndarray

    def __post_init__(self):
        center = np.array(self.center, dtype=float, copy=True)
        scale = np.array(self.scale, dtype=float, copy=True)
        if (center.shape != (10,) or scale.shape != (10,) or not np.isfinite(center).all()
                or not np.isfinite(scale).all() or np.any(scale <= 0)):
            raise ValueError('Invalid location or scale')
        for key, value in [('center', center), ('scale', scale)]:
            value.setflags(write=False)
            object.__setattr__(self, key, value)

    def transform(self, X, side='C'):
        return (features(X, side)-self.center)/self.scale


def fit_scaler(X, side, *, split='train'):
    if split != 'train':
        raise ValueError('Moments are training-only')
    raw = features(X, side)
    # Identical decimals can have a nonzero computed standard deviation due to rounding.
    if np.any(np.ptp(raw, axis=0) == 0):
        raise ValueError('A training feature has zero variance')
    return Scaler(raw.mean(axis=0), raw.std(axis=0, ddof=0))


def _price(x, side, f, df, residual):
    # d(S f)/dS = f + S * df/dlog(K/S) * (-1/S), all other inputs fixed.
    price = x[:, 0]*f
    delta = f-df
    if residual:
        base, greek = anchor(x, side)
        price += base
        delta += greek
    return price, delta


def linear_benchmark(X, side, price):
    """Fit least squares once on training sides and return a price/delta callable."""
    scaler = fit_scaler(X, side)
    z = scaler.transform(X, side)
    y = normalised_target(X, side, price)
    b = np.linalg.lstsq(np.column_stack((np.ones(len(z)), z)), y, rcond=None)[0]

    def predict(inputs, side='C'):
        x = _matrix(inputs)
        f = b[0]+scaler.transform(x, side)@b[1:]
        return _price(x, side, f, b[1]/scaler.scale[0], False)

    return predict


def network(X, side, scaler, layers, activation='softplus', residual=False):
    """Propagate the log-moneyness tangent through every layer in float64."""
    if activation not in ('softplus', 'silu') or not layers:
        raise ValueError('Supply hidden activation and nonempty layer sequence')
    x = _matrix(X)
    value = scaler.transform(x, side)
    tangent = np.zeros_like(value)
    tangent[:, 0] = 1/scaler.scale[0]
    for i, (weight, bias) in enumerate(layers):
        w, b = np.asarray(weight, dtype=float), np.asarray(bias, dtype=float)
        if (w.ndim != 2 or w.shape[0] != value.shape[1] or b.shape != (w.shape[1],)
                or not np.isfinite(w).all() or not np.isfinite(b).all()):
            raise ValueError('Invalid dense layer')
        z = value@w+b
        tangent = tangent@w
        if i+1 == len(layers):
            if z.shape[1] != 1:
                raise ValueError('Use one normalised price output')
            return _price(x, side, z[:, 0], tangent[:, 0], residual)
        sig = expit(z)
        if activation == 'softplus':
            value = np.logaddexp(0., z)
            tangent *= sig
        else:
            value = z*sig
            tangent *= sig*(1+z*(1-sig))


def gradient_checks(predict, X, side, tolerance=1e-6):
    """Rebuild the full price at S(1±h), leaving K and all other coordinates unchanged."""
    x = _matrix(X)
    cp = _sign(side, len(x))
    delta = predict(x, cp)[1]
    if not np.isfinite(delta).all():
        raise ValueError('Invalid spot derivative')
    low, high = CFG['market']['strike_to_spot']
    records = []
    for h in BUMPS:
        u, d = x.copy(), x.copy()
        u[:, 0] *= 1+h
        d[:, 0] *= 1-h
        fd = (predict(u, cp)[0]-predict(d, cp)[0])/(2*x[:, 0]*h)
        err = abs(fd-delta)
        if not np.isfinite(err).all():
            raise ValueError('Invalid central difference')
        edge = (u[:, 1]/u[:, 0] < low) | (d[:, 1]/d[:, 0] > high)
        for label, mask in [('all', np.ones(len(x), dtype=bool)), ('edge', edge)]:
            subset = err[mask]
            records.append(dict(h=h, region=label, count=len(subset),
                                mae=float(subset.mean()) if subset.size else None,
                                maximum=float(subset.max()) if subset.size else None,
                                breaches=int(np.sum(subset > tolerance))))
    return records


def nested_groups(groups):
    """Single deterministic order shared by all trials, independent of row order."""
    groups = np.asarray(groups)
    if groups.ndim != 1 or groups.dtype.kind not in 'iu':
        raise ValueError('Expected integer surface IDs')
    unique = np.unique(groups)
    if not len(unique) or len(unique)%4:
        raise ValueError('Use a multiple of four complete groups')
    rng = np.random.default_rng(np.random.SeedSequence([SEEDS[0], 11, 0]))
    perm = rng.permutation(unique)
    return {q/4:perm[:len(perm)*q//4].copy() for q in (1, 2, 4)}


def paired_rows(X, group, pair, split):
    """Expand stage 10 pair-level economic inputs in C, P order without reading targets."""
    if split not in ('train', 'validation'):
        raise ValueError('Development phases only')
    x = _matrix(X)
    if np.shape(group)!=(len(x),) or np.shape(pair)!=(len(x),):
        raise ValueError('Expected one group and pair ID per state')
    return dict(X=np.repeat(x,2,axis=0), side=np.tile(['C','P'],len(x)),
                group=np.repeat(group,2),pair=np.repeat(pair,2),split=split)


def check_development(train, validation):
    """Check long-form option sides; a numerical exclusion must follow this identity audit."""
    seen = {'group': set(), 'pair': set(), 'surface': set(), 'contract': set()}
    for name, block in [('train', train), ('validation', validation)]:
        x = _matrix(block['X'])
        cp = _sign(block['side'], len(x))
        g, k = (np.asarray(block[field]) for field in ('group', 'pair'))
        if block['split'] != name or g.shape != (len(x),) or k.shape != (len(x),):
            raise ValueError('Wrong phase or row count')
        if g.dtype.kind not in 'iu' or k.dtype.kind not in 'iu':
            raise ValueError('Integer surface and pair identifiers required')
        ids, counts = np.unique(g, return_counts=True)
        if not np.all(counts == 32):
            raise ValueError('Expected sixteen pairs per ordinary group')
        order = np.lexsort((cp, k))
        i, j = order[::2], order[1::2]
        if (len(np.unique(k)) != len(i) or not np.array_equal(k[i], k[j])
                or not np.all(cp[i] == -cp[j]) or not np.array_equal(x[i], x[j])
                or not np.array_equal(g[i], g[j])):
            raise ValueError('Broken option pair')
        # Include continuous economic identities, so changing an ID cannot hide a duplicate.
        surfaces = {}
        local = dict(group=set(ids), pair=set(k[i]), contract=set(map(tuple, x[i])))
        for key, row in zip(g[i], x[i, 5:]):
            if surfaces.setdefault(key, tuple(row)) != tuple(row):
                raise ValueError('Different Heston states inside one surface')
        local['surface'] = set(surfaces.values())
        if len(local['surface']) != len(ids) or len(local['contract']) != len(i):
            raise ValueError('Repeated parameter surface or economic contract')
        for category, values in local.items():
            if seen[category].intersection(values):
                raise ValueError('Cross-phase reuse of '+category)
            seen[category].update(values)
    return {k:len(v) for k,v in seen.items()}


@dataclass(frozen=True)
class Trial:
    id: int
    kind: str
    activation: str
    width: int
    depth: int
    rate: float
    seed: int
    fraction: float = 1.
    use: str = 'screen'
    batch_size: int = TRAIN['batch_size']
    max_epochs: int = TRAIN['max_epochs']
    patience: int = TRAIN['early_stopping_patience']

    @property
    def parameters(self):
        return (10+1)*self.width+(self.depth-1)*(self.width+1)*self.width+self.width+1


def candidate_grid():
    """First eight direct trials, with no validation-dependent allocation yet."""
    settings = product(TRAIN['hidden_width_candidates'], TRAIN['hidden_layer_candidates'],
                       TRAIN['learning_rate_candidates'])
    return tuple(Trial(i, 'direct', 'softplus', w, d, lr, SEEDS[0])
                 for i, (w,d,lr) in enumerate(settings, 1))


def residual_grid():
    return tuple(Trial(i, 'residual', 'silu', 128, 4, lr, SEEDS[0])
                 for i,lr in enumerate(TRAIN['learning_rate_candidates'], 14))


def complete_grid(direct_id, residual_id):
    """Fill repeat and nested rows only after the first-seed screens."""
    direct = {p.id:p for p in candidate_grid()}[direct_id]
    residual = {p.id:p for p in residual_grid()}[residual_id]
    runs = [*candidate_grid(), replace(direct,id=9,activation='silu',use='activation_check')]
    for first, model in [(10, direct), (16, residual)]:
        if first == 16:
            runs.extend(residual_grid())
        runs.extend(replace(model,id=first+i,seed=seed,use='repeat')
                    for i,seed in enumerate(SEEDS[1:]))
        runs.extend(replace(model,id=first+2+i,fraction=fraction,use='learning_curve')
                    for i,fraction in enumerate((.25,.50)))
    if [r.id for r in runs] != list(range(1,20)):
        raise ValueError('Incomplete registration')
    return tuple(runs)


def select_trial(rows, kind=None):
    """Require the complete primary screen, including explicit failures; tie by trial ID."""
    expected = {}
    if kind in (None,'direct'):
        expected.update({t.id:t for t in candidate_grid()})
    if kind in (None,'residual'):
        expected.update({t.id:t for t in residual_grid()})
    if not expected:
        raise ValueError('Unknown family')
    seen = set()
    eligible = []
    for row in rows:
        if row['id'] not in expected:
            continue
        trial = expected[row['id']]
        if row['id'] in seen or row['split']!='validation' or row['trial']!=trial:
            raise ValueError('Duplicate, data leakage or configuration drift')
        seen.add(row['id'])
        if row['status']=='failed':
            continue
        if row['status']!='ok' or not np.isfinite(row['price_mae']) or row['price_mae']<0:
            raise ValueError('Expected validation price MAE or explicit failure')
        eligible.append(row)
    if set(expected)!=seen or not eligible:
        raise ValueError('Incomplete or failed validation screen')
    return min(eligible,key=lambda r:(r['price_mae'],r['id']))
