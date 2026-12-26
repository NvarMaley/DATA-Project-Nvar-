"""Deterministic paired surface design for notebook 10. Developed with Codex."""
import hashlib
import json
import numpy as np
from scipy.stats import qmc
from .stage import ROOT

SETTINGS = ROOT/'config/acceptance.json'
CFG = json.loads(SETTINGS.read_text())
KEYS = ('spot','strike','T','r','q','v0','kappa','theta','xi','rho')
FEATURES = ('log_KS', *KEYS[2:], 'side')
BOX = np.array([CFG['bounds'][key] for key in KEYS[5:]], dtype=float)
SPLITS = ('train','validation','test','stress')
SIZES = (2800,600,600,1024)
SCHEME = 'heston-surface-v1'
SPOT = 2500.
SEEDS = CFG['seeds']


def design(smoke=False):
    """An ordinary group fixes the five Heston parameters. Other coordinates vary by cell."""
    counts = (8,4,4,4) if smoke else SIZES
    ordinary = sum(counts[:3])
    master = np.random.SeedSequence(SEEDS['synthetic'])
    lhs,permutation,*streams = master.spawn(5)
    latin = qmc.LatinHypercube(d=5,seed=int(lhs.generate_state(1)[0])).random(ordinary)
    vectors = qmc.scale(latin,*BOX.T)
    ids = np.random.default_rng(permutation).permutation(ordinary)
    result = {}
    offset = 0
    for i,(name,count) in enumerate(zip(SPLITS,counts)):
        if name=='stress':
            rng = np.random.default_rng(SEEDS['stress'])
            group = np.arange(ordinary,ordinary+count)
            state = rng.uniform(*BOX.T,size=(count,5))
            state[:,0] = rng.uniform(.25,.36,count)
            state[:,3] = np.where(group%2, rng.uniform(1.5,2,count),rng.uniform(.001,.049,count))
            ratio = np.where(group%2,rng.uniform(.5,.69,count),rng.uniform(1.31,1.5,count))
            days = rng.uniform(1,6,count)
            cell = np.full(count,-1)
        else:
            rng = np.random.default_rng(streams[i])
            group = np.repeat(np.sort(ids[offset:offset+count]),16)
            offset += count
            state = vectors[group]
            cell = np.tile(np.arange(16),count)
            ratio = .7+.15*(cell%4+rng.random(len(group)))
            days = 7+(365-7)*(cell//4+rng.random(len(group)))/4
        X = np.column_stack((np.full(len(group),SPOT),SPOT*ratio,days/365,
                             rng.uniform(-.01,.08,len(group)),rng.uniform(-.25,.15,len(group)),state))
        result[name] = dict(X=X,group=group,cell=cell,pair=group*16+np.maximum(cell,0))
    verify_design(result,counts)
    verify_ranges(result)
    return result


def verify_design(parts,counts=SIZES):
    """Reject duplicate economic surfaces, even when assigned different integer IDs."""
    matrices,groups,pairs = [],[],[]
    for name,count in zip(SPLITS,counts):
        part = parts[name]
        m = 1 if name=='stress' else 16
        X,g,c = part['X'],part['group'],part['cell']
        if X.shape!=(count*m,10) or not np.isfinite(X).all() or np.any(X[:,0]!=SPOT):
            raise ValueError('Design dimension or units')
        if not (np.all(g.reshape(-1,m)==g[::m,None]) and
                np.all(X[:,5:].reshape(-1,m,5)==X[::m,None,5:])):
            raise ValueError('Split surface')
        if m==16:
            bins = np.floor((X[:,1]/SPOT-.7)/.15)+4*np.floor((X[:,2]*365-7)*4/358)
            if not (np.array_equal(c,np.tile(np.arange(16),count)) and np.array_equal(c,bins)):
                raise ValueError('Unbalanced cells')
            if not np.all((X[:,5:]>=BOX[:,0]) & (X[:,5:]<=BOX[:,1])):
                raise ValueError('Outside Heston box')
        if not np.array_equal(part['pair'],16*g+np.maximum(c,0)):
            raise ValueError('Pair identity')
        matrices.append(X[::m,5:])
        groups.append(g[::m])
        pairs.append(part['pair'])
    if (len(np.unique(np.concatenate(groups)))!=sum(counts) or
        len(np.unique(np.concatenate(matrices),axis=0))!=sum(counts) or
        len(np.unique(np.concatenate(pairs)))!=sum(map(len,pairs))):
        raise ValueError('Reused surface or pair')


def input_hash(data):
    h = hashlib.sha256()
    order = np.argsort(data['pair'])
    for name in ('group','cell','pair','X'):
        h.update(np.ascontiguousarray(data[name][order],dtype='<f8' if name=='X' else '<i8').tobytes())
    return h.hexdigest()


def support(X):
    X = np.asarray(X,dtype=float)
    limits = np.vstack(([.7,1.3],[7/365,1],[-.01,.08],[-.25,.15],BOX))
    observed = np.column_stack([X[:,1]/X[:,0],X[:,2:]])
    return ~np.isfinite(observed)|(observed<limits[:,0])|(observed>limits[:,1])


def verify_ranges(parts):
    """Check market coordinates and all stress wings independently of the sampler."""
    for name, part in parts.items():
        X = part['X']
        ratio = X[:, 1] / X[:, 0]
        days = 365 * X[:, 2]
        rates = X[:, 3:5]
        if not np.all((rates >= [-.01, -.25]) & (rates <= [.08, .15])):
            raise ValueError('Rate or carry outside design')
        if name == 'stress':
            high = part['group'] % 2 == 1
            wing = np.where(high, (ratio >= .5) & (ratio <= .69),
                            (ratio >= 1.31) & (ratio <= 1.5))
            vol = np.where(high, (X[:, 8] >= 1.5) & (X[:, 8] <= 2),
                           (X[:, 8] >= .001) & (X[:, 8] <= .049))
            if not np.all(wing & vol & (days >= 1) & (days <= 6)
                          & (X[:, 5] >= .25) & (X[:, 5] <= .36)):
                raise ValueError('Invalid stress coordinates')
            columns = [1, 2, 4]
            state = X[:, 5:][:, columns]
            if not np.all((state >= BOX[columns, 0]) & (state <= BOX[columns, 1])):
                raise ValueError('Stress parameter outside design')
        elif support(X).any():
            raise ValueError('Invalid ordinary coordinates')
