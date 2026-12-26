"""Exact four-interface coalition algebra for study 21. OpenAI Codex assisted."""
from itertools import combinations,permutations
from math import factorial
import numpy as np

PLAYERS=('P','C','H','R')
PAIRS=list(combinations(range(4),2))
ENGINES=('scalar','guarded','mlp')
KEYS=[(engine,cal) for cal in ENGINES for engine in ENGINES
      if engine==cal or engine=='mlp' or cal=='mlp']
GROWTH=np.exp(.03/365)
FEE=1.e-4
CARRY=.015/365


def selectors(reference,mask):
    if reference not in ENGINES[:2] or mask not in range(16):
        raise ValueError('Invalid mask or reference')
    return tuple('mlp' if mask & (1<<i) else reference for i in range(4))


def isolate(fn=selectors):
    for reference in ENGINES[:2]:
        for mask in range(16):
            start=fn(reference,mask)
            if mask==0 and start!=(reference,)*4:
                raise ValueError('Wrong baseline')
            for i in range(4):
                other=fn(reference,mask^(1<<i))
                if [j for j in range(4) if start[j]!=other[j]]!=[i]:
                    raise ValueError('Coupled module selector')
                if other[i] not in (reference,'mlp'):
                    raise ValueError('Unexpected implementation')


def matrices():
    marginal=np.zeros((4,16))
    by_order=np.zeros_like(marginal)
    interaction=np.zeros((6,16))
    for i in range(4):
        for m in range(16):
            if m&(1<<i):
                continue
            size=m.bit_count()
            a=factorial(size)*factorial(3-size)/24
            marginal[i,m]-=a
            marginal[i,m|(1<<i)]+=a
    for order in permutations(range(4)):
        mask=0
        for i in order:
            by_order[i,mask]-=1/24
            mask|=1<<i
            by_order[i,mask]+=1/24
    for p,(i,j) in enumerate(PAIRS):
        a,b=1<<i,1<<j
        for m in range(16):
            if m&(a|b):
                continue
            s=m.bit_count()
            c=factorial(s)*factorial(2-s)/6
            interaction[p,[m,m+a,m+b,m+a+b]]+=np.array([1,-1,-1,1])*c
    return marginal,by_order,interaction


SUBSET,ORDERS,INTERACTION=matrices()


def explain(values):
    values=np.asarray(values,float)
    if values.shape[-1]!=16 or not np.isfinite(values).all():
        raise ValueError('Missing coalition')
    delta=values-values[...,0,None]
    phi=delta@SUBSET.T
    np.testing.assert_allclose(phi,delta@ORDERS.T,atol=1e-9,rtol=1e-12)
    if np.any(abs(phi.sum(-1)-delta[...,15])>1e-8*np.maximum(1,abs(delta[...,15]))):
        raise ArithmeticError('Failed efficiency')
    return phi,delta@INTERACTION.T


def hedge(spot,holdings):
    """Final index-point gains, independent of initial option premium."""
    if holdings.shape!=(len(spot),10) or spot.shape!=(len(holdings),11):
        raise ValueError('Ten pre-liquidation decisions required')
    cash=np.zeros(len(spot))
    old=np.zeros_like(cash)
    for j,a in enumerate(holdings.T):
        trade=a-old
        cash=(cash-spot[:,j]*(trade+FEE*abs(trade)))*GROWTH+a*spot[:,j]*CARRY
        old=a
    return cash+spot[:,10]*(old-FEE*abs(old))


def endpoint(spot,holdings,premium,residual):
    """Independent cumulative gains representation, including entry/exit charges."""
    trades=np.diff(np.pad(holdings,((0,0),(1,1))),axis=1)
    growth=np.exp(.03/365*np.arange(10,-1,-1))
    gains=holdings*(spot[:,1:]-spot[:,:10]*(GROWTH-CARRY))
    wealth=premium*growth[0]+gains@growth[1:]-FEE*(abs(trades)*spot)@growth
    return 100*(residual-wealth)


def game(reference,initial,net,residual,external=None,dynamic=True):
    """Returns a 16 by n matrix in USD. Each row has its own validity mask."""
    rows=[]
    for mask in range(16):
        p,c,h,r=selectors(reference,mask)
        entry=initial[KEYS.index((p,c))] if external is None else external
        proceeds=net[KEYS.index((h,c))] if dynamic else 0.
        liability=residual[KEYS.index((r,c))]
        rows.append(100*(liability-proceeds-entry*np.exp(.03*10/365)))
    return np.stack(rows)


def es(x):
    """ES at 97.5% with fractional mass, for arrays ending in path ID."""
    n=x.shape[-1]
    if n<1 or not np.isfinite(x).all():
        raise ValueError('Missing or nonfinite paths')
    m=(n+39)//40
    top=np.partition(x,-m,axis=-1)[...,-m:]
    return (top.sum(-1)-(m-n/40)*top[...,0])/(n/40)
