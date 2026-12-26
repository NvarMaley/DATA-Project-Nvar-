"""Short-call self-financing checks, notebook 16. OpenAI Codex assisted."""
import numpy as np


def ledger(spot, positions, premium, strike, rate, carry, *, fee_bps=1., interval=1,
           maturity=30/365, multiplier=100.):
    """All cash flows in index points until final conversion to USD. No expiry action."""
    s=np.asarray(spot,dtype=float)
    h=np.asarray(positions,dtype=float)
    if s.ndim!=2 or len(s)==0 or s.shape[1]<2 or not np.isfinite(s).all() or np.any(s<=0):
        raise ValueError('Expected positive paths with terminal spots')
    n, steps=len(s),s.shape[1]-1
    if type(interval) is not int or interval<1 or h.shape!=(n,steps):
        raise ValueError('Exactly one pre-expiry decision per step required')
    if not np.isfinite(h).all() or not np.isfinite([strike,rate,carry,fee_bps,maturity,multiplier]).all():
        raise ValueError('Nonfinite input')
    if fee_bps<0 or min(strike,maturity,multiplier)<=0:
        raise ValueError('Invalid contract or fee')
    initial=np.broadcast_to(np.asarray(premium,dtype=float),(n,))
    if not np.isfinite(initial).all() or np.any(initial<0):
        raise ValueError('Invalid premium')
    dt=maturity/steps
    held=h[:,np.arange(steps)//interval*interval]
    after=np.column_stack((held,np.zeros(n)))
    before=np.column_stack((np.zeros(n),held))
    changes=after-before
    turnover=abs(changes)*s
    fees=turnover*fee_bps/10000
    dividends=np.zeros_like(s)
    dividends[:,1:]=held*s[:,:-1]*carry*dt
    payoff=np.zeros_like(s)
    payoff[:,-1]=np.maximum(s[:,-1]-strike,0.)
    flows=dividends-changes*s-fees-payoff
    flows[:,0]+=initial
    cash=np.empty_like(s)
    interest=np.zeros_like(s)
    cash[:,0]=flows[:,0]
    for j in range(1,steps+1):
        interest[:,j]=cash[:,j-1]*np.expm1(rate*dt)
        cash[:,j]=cash[:,j-1]+interest[:,j]+flows[:,j]
    # Independent terminal representation: accumulate gains on holdings and funding.
    factors=np.exp(rate*dt*np.arange(steps,-1,-1))
    gains=held*(s[:,1:]-s[:,:-1]*np.exp(rate*dt))+dividends[:,1:]
    terminal=initial*factors[0]+gains@factors[1:]-fees@factors-payoff[:,-1]
    discrepancy=multiplier*(cash[:,-1]-terminal)
    if not np.isfinite(discrepancy).all() or np.any(abs(discrepancy)>1e-6):
        raise ArithmeticError('Unbalanced USD ledger')
    return dict(cash=cash,holding=after,trade=changes,interest=interest,dividends=dividends,
                fees=fees,turnover=turnover,payoff=payoff,loss=-multiplier*cash[:,-1],
                discrepancy=discrepancy)


def tail(loss, level):
    """Lower empirical VaR, with fractional ES mass shared equally at the boundary."""
    x=np.asarray(loss,dtype=float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or not 0<level<1:
        raise ValueError('Finite loss vector and confidence in (0,1) required')
    count=len(x)
    mass=count*(1.-level)
    if abs(mass-round(mass))<1e-10 and round(mass)>0:
        mass=float(round(mass))
    index=max(0,count-int(np.floor(mass))-1)
    threshold=float(np.partition(x,index)[index])
    w=(x>threshold).astype(float)
    ties=x==threshold
    w[ties]=(mass-w.sum())/ties.sum()
    if not np.all((w>=0)&(w<=1)) or not np.isclose(w.sum(),mass,rtol=0,atol=1e-9):
        raise ArithmeticError('Tail mass drift')
    return dict(var=threshold,es=float(x@w/mass),mass=mass,weights=w)


def matched_tail(base, alternative, level):
    """Match path IDs upstream and measure a change in ES separately from ES of changes."""
    a,b=np.asarray(base,float),np.asarray(alternative,float)
    if a.shape!=b.shape:
        raise ValueError('Mismatched loss vectors')
    left,right=tail(a,level),tail(b,level)
    changes=b-a
    return dict(base_es=left['es'],alternative_es=right['es'],
                es_gap=right['es']-left['es'],paired_change_es=tail(changes,level)['es'],
                baseline_tail_change=float(changes@left['weights']/left['mass']))


def coupled_paths(spot, params, rate, carry, seed, count=10000):
    """Thirty calendar days under Q. Couple all grids by summed Brownian increments."""
    if type(count) is not int or count<1 or not np.isfinite([spot,rate,carry,*params]).all():
        raise ValueError('Invalid simulation settings')
    v0,kappa,theta,xi,rho=params
    if min(spot,kappa,theta,xi)<=0 or v0<0 or abs(rho)>1:
        raise ValueError('Invalid Heston state')
    stream=np.random.default_rng(seed)
    increments=stream.standard_normal((count,120,2))*np.sqrt(30/365/120)
    for steps in (30,60,120):
        dt=30/365/steps
        shocks=increments.reshape(count,steps,120//steps,2).sum(axis=2)
        s=np.empty((count,steps+1))
        v=np.empty_like(s)
        s[:,0],v[:,0]=spot,v0
        for j in range(steps):
            variance=np.maximum(v[:,j],0.)
            dw=shocks[:,j,0]
            dz=rho*dw+np.sqrt(1-rho**2)*shocks[:,j,1]
            s[:,j+1]=s[:,j]*np.exp((rate-carry-.5*variance)*dt+np.sqrt(variance)*dw)
            v[:,j+1]=v[:,j]+kappa*(theta-variance)*dt+xi*np.sqrt(variance)*dz
        if not np.isfinite(v).all() or not np.isfinite(s).all() or (s<=0).any():
            raise ArithmeticError('Simulation failed')
        yield steps,s,v
