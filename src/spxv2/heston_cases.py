"""Preparation-only Heston fixture contract. OpenAI Codex assisted."""
from dataclasses import dataclass,asdict,replace
from pathlib import Path
from itertools import product
from hashlib import sha256
import json
import numpy as np
from .stage import ROOT,digest

BASE=ROOT/'runs/heston'
TOL_P,TOL_D=1e-4,1e-6
NODES=(64,128,256,512)
LIMITS=(100,200,400,800)
BUMPS=(1e-4,5e-5,1e-5,2e-6)
SCALE=.1
CONTROL=(1024,1600)
SEED=271000
SCHEME='04-label-free-synthetic-v1'


@dataclass(frozen=True)
class Option:
    name:str
    spot:float
    strike:float
    t:float
    r:float
    q:float
    v0:float
    kappa:float
    theta:float
    xi:float
    rho:float
    side:str

    def surface(self):
        return (self.spot,self.t,self.r,self.q,self.v0,self.kappa,self.theta,self.xi,self.rho)


def fixtures():
    # One entry per surface. Each gives eight distinct strikes and two sides.
    settings=[
      ('base',90,.03,.015,.04,2,.04,.3,-.7),
      ('trading_week',7,.04,.02,.04,2,.04,.3,-.7),
      ('one_day',1,.08,-.25,.04,2,.04,.3,-.7),
      ('last_day_low',1,-.01,.15,.0025,.1,.0025,.05,-.95),
      ('last_week_high',6,.08,.15,.36,10,.25,2,.2),
      ('annual',365,.08,-.25,.25,10,.25,.05,.2),
      ('negative',180,-.01,.15,.03,2,.06,.3,-.4),
      ('positive_carry',60,.08,-.25,.12,1,.09,.8,-.75),
      ('symmetric',21,.0,.0,.05,1,.03,.3,0),
      ('leverage',45,.01,.025,.025,.5,.08,1.25,-.95),
      ('feller_equal',63,.02,.01,.04,2,.0625,.5,-.7),
      ('feller_failed',30,.03,.02,.02,.25,.04,1.,-.85),
      ('slow_decay',365,-.01,.15,.0025,.1,.0025,2.,-.95),
      ('fast_reversion',90,.025,.01,.25,10,.0025,.05,-.95),
      ('zero_shift',120,.05,.02,.05,.1,.04,.5,.2),
      ('negative_shift',365,.08,.02,.04,.1,.04,2.,.2),
      ('nearly_constant',30,.02,.01,.09,1,.04,1e-6,-.6),
      ('constant',182,.03,.02,.09,1,.04,0.,-.6),
      ('zero_kappa',90,.01,.015,.09,0.,.04,0.,0.),
      ('tiny_variance',7,.0,.0,.0001,1.,.0001,.05,0.),
      ('near_expiry',.125,.03,.01,.04,1,.04,.4,-.65),
      ('high_variance',270,.05,-.03,.36,.5,.25,2.,-.95)]
    arr=[]
    for i,(label,days,r,q,v0,k,th,xi,rho) in enumerate(settings):
        s=2500.
        for j,m in enumerate((.5,.7,.97,1,1.03,1.15,1.3,1.5)):
            for side in ('C','P'):
                arr.append(Option(f'fixture_{i:02d}_{label}_{j}_{side}',s,s*m,days/365,r,q,v0,k,th,xi,rho,side))
    if len(arr)!=352:
        raise ValueError('Fixture coverage')
    limits=json.loads((ROOT/'config/acceptance.json').read_text())['bounds']
    grid=[(limits[k][0],sum(limits[k])/2,limits[k][1]) for k in ('v0','kappa','theta','xi','rho')]
    for i,parameter in enumerate(product(*grid)):
        # Cross the entire parameter box on a single validation-independent contract.
        for cp in ('C','P'):
            arr.append(Option(f'corner_{i:03d}_{cp}',2500.,2500.,30/365,.03,.01,*parameter,cp))
    if len(arr)!=838 or len(set(o.name for o in arr))!=838:
        raise ValueError('Bad corner list')
    return arr


def hedge_states():
    """Paired one-day deterministic scenario grid. No fitted state or realised price."""
    rows=[]
    for index,(move,shock) in enumerate(product(np.linspace(-.08,.08,41),(.5,.75,1.,1.3,1.75))):
        rows.append(Option(f'hedge_{index:03d}',2500*float(1+move),2500.,29/365,.03,.015,
                           .04*shock,2,.04,.3,-.7,'C'))
    return rows


def lock():
    """Create immutable design before any residuals are read."""
    BASE.mkdir(mode=0o700,parents=True,exist_ok=True)
    if BASE.is_symlink() or BASE.parent.is_symlink():
        raise PermissionError('Linked workspace')
    controls=fixtures()
    held=hedge_states()
    design=dict(scope='Development numerical controls only. No model selection.',
        fixtures=[asdict(x) for x in controls],hedges=[asdict(x) for x in held],
        hash_of_bounds=digest(ROOT/'config/acceptance.json'),nodes=NODES,limits=LIMITS,
        extra=CONTROL,tail_scale=SCALE,bumps=BUMPS,seed=SEED,tol_price=TOL_P,tol_delta=TOL_D,
        grid_rule='u=0.1 expm1(x), x in [0,log1p(cutoff/0.1)]',
        scalar='adaptive standardised probabilities 0/64/128/256 then residual',
        subset='all breaches plus every 31st passing ordinal',
        portfolio='short one ATM call, ACT/365 30 to 29, cash grows at r, reinvested equity yield, 100 multiplier, equal state mass',
        masks='Synthetic controls only. B08 production propagation pending.')
    payload=(json.dumps(design,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    file=ROOT/'config/heston_06_fixtures.json'
    if not file.exists():
        with file.open('xb') as stream:
            stream.write(payload)
    if digest(file)!=sha256(payload).hexdigest():
        raise ValueError('Frozen manifest changed')
    return controls,held,digest(file)
