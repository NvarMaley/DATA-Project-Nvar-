"""Independent Black–Scholes controls. OpenAI Codex assisted."""
from itertools import product
import math
from scipy.stats import norm
from scipy.optimize import brentq
import numpy as np
from .black_scholes import Engine,OUTCOMES


def oracle(s,k,t,r,q,v,side):
    """Direct risk-neutral normal formula with a continuous dividend yield."""
    a=(math.log(s/k)+(r-q+v*v/2)*t)/(v*math.sqrt(t))
    b=a-v*math.sqrt(t)
    phi=1 if side=='C' else -1
    return phi*(s*math.exp(-q*t)*norm.cdf(phi*a)-k*math.exp(-r*t)*norm.cdf(phi*b))


def verify_analytical(engine=None):
    engine=engine or Engine()
    peak=dict(price=0.,parity=0.,delta=0.,parity_delta=0.,greeks=0.)
    anchors=[engine.quote(100,100,1,.05,0,.2,j) for j in ('C','P')]
    for row,known in zip(anchors,[(10.450583572185565,.6368306511756191),
                                  (5.573526022256971,-.3631693488243809)]):
        if max(abs(a-b) for a,b in zip(row,known))>1e-12:
            raise ArithmeticError('Known quote')
    regular=singular=roots=0
    for s,ratio,t,r,q,v in product([100.,4500.],[0.25,.7,.94,1.,1.12,1.4,4.],
                                 [1/365,7/365,90/365,1,2.5],[-.03,.05],[0,.045],[.05,.2,.9]):
        k=s*ratio
        a=engine.quote(s,k,t,r,q,v,'C')
        b=engine.quote(s,k,t,r,q,v,'P')
        parity=abs(a[0]-b[0]-(s*math.exp(-q*t)-k*math.exp(-r*t)))/max(1,s)
        peak['parity']=max(peak['parity'],parity)
        peak['parity_delta']=max(peak['parity_delta'],abs(a[1]-b[1]-math.exp(-q*t)))
        for typ,row in [('C',a),('P',b)]:
            ref=oracle(s,k,t,r,q,v,typ)
            h=1e-6*s
            num=(oracle(s+h,k,t,r,q,v,typ)-oracle(s-h,k,t,r,q,v,typ))/(2*h)
            peak['price']=max(peak['price'],abs(row[0]-ref)/max(1,s))
            peak['delta']=max(peak['delta'],abs(row[1]-num))
            peak['greeks']=max(peak['greeks'],abs(a[2]-b[2]))
            regular+=1
            if row[2]>.01*s and 0.95<ratio<1.15:
                recovered=engine.evaluate([[s,s*math.exp((r-q)*t),k,math.exp(-r*t),t,
                                             1 if typ=='C' else -1,row[0],np.nan]])[0]
                if recovered[0]!=0 or abs(recovered[1]-v)>1e-9:
                    raise ArithmeticError('Identifiable synthetic root')
                roots+=1
    for t,r,k,typ in product([0.,1.],[-.05,0.,.08],[80,100,120],['C','P']):
        s=100.
        price,delta,_=engine.quote(s,k,t,r,r,0 if t else .3,typ)
        eps=1 if typ=='C' else -1
        df=math.exp(-r*t)
        slope=eps*df*(.5 if k==s else int(eps*(s-k)>0))
        if abs(price-df*max(eps*(s-k),0))>1e-11 or abs(delta-slope)>1e-13:
            raise ArithmeticError('Singular price or slope')
        singular+=1
    if peak['price']>1e-10 or peak['parity']>1e-9 or peak['delta']>2e-7 or peak['parity_delta']>2e-12 or peak['greeks']>1e-12:
        raise ArithmeticError('Analytical gate')
    fixture=[[100,100,100,1,1,1,amount,np.nan] for amount in (-.01,0,101,100,99.9999,7.9655674554058)]
    fixture.extend([[100,np.nan,100,1,1,1,1,np.nan],[100,100,100,1,0,1,0,np.nan],
                    [100,100,125,1,1,1,1e-14,np.nan],[100,100,100,1,1,1,math.nan,np.nan]])
    status=[OUTCOMES[int(v)] for v in engine.evaluate(fixture)[:,0]]
    if status!=['below','boundary','above','boundary','unbracketed','success','no_carry','expired','flat_vega','invalid']:
        raise ValueError(status)
    caps=[]
    for vol in (.2,1.,1.3,2.8,5.):
        observed=engine.quote(100,100,1,0,0,vol,'C')[0]
        answer=engine.evaluate([[100,100,100,1,1,1,observed,math.nan]])[0]
        if answer[0] or abs(answer[1]-vol)>1e-9:
            raise ArithmeticError('Brent expansion error')
        caps.append(int(answer[-1]))
    if caps!=[1,1,2,4,8]:
        raise ArithmeticError('Unexpected bracket')
    return dict(fixture_prices=[list(x) for x in anchors],peaks=peak,regular=regular,limiting=singular,
                recovered=roots,statuses=status,upper_endpoints=caps)
