"""Optional local numerical diagnostic for Chapter 17. OpenAI Codex assisted."""
from collections import Counter
import numpy as np
from spxv2.heston_cases import BASE, Option
from spxv2.heston_scalar import ScalarCompiler, adaptive
from spxv2.heston_batch import guarded, legal
from spxv2.support_review import _streams, FOLDER, PLAN
from spxv2.stage import digest


def rejected_options():
    params = FOLDER/'params.json'
    with np.load(FOLDER/'deltas.npz') as z, np.load(FOLDER/'hedge16.npz') as h:
        np.testing.assert_array_equal(z['seeds'], np.repeat(PLAN['hedging_seeds'], 10000))
        np.testing.assert_array_equal(z['path'], np.tile(np.arange(10000), 3))
        for field in ('seeds', 'path'):
            np.testing.assert_array_equal(h[field], z[field])
        if str(z['params_sha256']) != digest(params):
            raise ValueError('Parameter mismatch')
        delta = z['delta']
        np.testing.assert_array_equal(np.argwhere(np.isnan(delta)), h['rejected'])
        if not np.isfinite(delta[[0, 2]]).all() or np.isinf(delta).any():
            raise ValueError('Unexpected missing decisions')
    for i, seed, spot, var, p in _streams(params):
        for r, t in np.argwhere(np.isnan(delta[1, i*10000:(i+1)*10000])):
            yield Option(f'{seed}-{r}-{t}', spot[r,t], PLAN['spot'], (30-t)/365,
                         PLAN['rate'], PLAN['carry'], max(var[r,t], 0.), *p[1:], 'C')


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    cc = ScalarCompiler()
    opts = list(rejected_options())
    fast, events, _ = guarded(opts, cc)
    print(cc.compiler)
    print('Archived rejections', len(opts), 'local rejections', sum(not x['valid'] for x in fast))
    print('Local triggers', Counter(e[1] for e in events))
    for tight in (False, True):
        counts = Counter()
        for o in opts:
            z = adaptive(o, cc, tight=tight)
            counts[tuple(z['warnings']), bool(legal(o, z['price'], z['delta']))] += 1
        print('Tight', tight, '(warnings, passes bounds)', counts)


if __name__ == '__main__':
    main()
