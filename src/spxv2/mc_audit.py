"""Synthetic MC evidence, using the numerical controls of 06 and 07."""
from dataclasses import replace
from time import perf_counter
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .mc import PLAN,FIELDS,METHODS,simulate,contributions,estimate,fit,timed,evolve,generator
from .heston_cases import fixtures
from .heston_scalar import adaptive,ScalarCompiler
from .heston_batch import guarded
from .pde import solve,extract
from .stage import ROOT,digest


def references(o,compiler,pde):
    out = []
    for side,name in [('C','call'),('P','put')]:
        contract = replace(o,side=side,name=o.name[:-1]+side)
        scalar = adaptive(contract,tight=True)
        batch = guarded([contract],compiler)[0][0]
        if scalar['warnings'] or not batch['valid']:
            raise ValueError(contract.name)
        fd = (np.nan,np.nan)
        if pde:
            fd = extract(solve(contract,320,160,160),o.spot,o.strike,o.v0)
        for i,key in enumerate(('price','delta')):
            out.append(dict(quantity=name+('_delta' if i else ''),scalar=scalar[key],
                            guarded=batch[key],route=batch['branch'],pde=fd[i]))
    return {row['quantity']:row for row in out}


def uncertainty(values):
    return values.std(ddof=1)/np.sqrt(len(values))


def audit():
    base = fixtures()[6]
    cases = [base,replace(base,v0=0.,theta=0.,xi=0.),replace(base,xi=0.),
             replace(base,strike=base.spot*1.5),replace(base,xi=1.5,rho=-.99)]
    rows,moments,diffs,bumps,checks = [],[],[],[],[]
    compiler = ScalarCompiler()
    for case,(label,o) in enumerate(zip(PLAN['scenarios'],cases)):
        refs = references(o,compiler,case==0)
        levels = PLAN['steps'] if case==0 else [256]
        sizes = PLAN['paths'] if case==0 else [16384]
        pilot_start = perf_counter()
        pilot = {}
        for n,plain,anti,_,_ in simulate(o,'pilot',0,case,PLAN['pilot_pairs'],levels):
            if case==0 and n==256:
                fragile = fit(contributions(o,anti[:4]).reshape(-1,2,5).mean(1))
            pilot[n] = [fit(contributions(o,plain)),fit(contributions(o,anti).reshape(-1,2,5).mean(1))]
        pilot_wall = perf_counter()-pilot_start
        for rep in range(PLAN['replicates']):
            previous = {}
            for n,plain,anti,v,negative in simulate(o,'production',rep,case,max(sizes)//2,levels):
                disc = np.exp(-o.r*o.t)
                decay = np.exp(-o.kappa*o.t)
                variance = o.xi**2*(1-decay)*(o.v0*decay+o.theta*(1-decay)/2)/o.kappa
                for key,values,theory in [('discounted_spot',disc*o.spot*plain,o.spot*np.exp(-o.q*o.t)),
                        ('variance',v,o.theta+(o.v0-o.theta)*decay),
                        ('variance_squared',v*v,variance+(o.theta+(o.v0-o.theta)*decay)**2)]:
                    se = uncertainty(values)
                    gap = values.mean()-theory
                    moments.append(dict(case=label,rep=rep,steps=n,quantity=key,paths=len(v),
                        sample=values.mean(),theory=theory,se=se,gap=gap,negative=negative,
                        updates=len(v)*n,negative_terminal=int((v<0).sum()),
                        flag=abs(gap)>max(3*se,1e-10)))
                raw = contributions(o,plain)
                paired = contributions(o,anti).reshape(-1,2,5).mean(1)
                if case==0 and n==256:
                    fragile_y = estimate(paired,fragile)
                    for j,key in enumerate(FIELDS):
                        checks.append(dict(rep=rep,quantity=key,paths=len(plain),pilot_pairs=2,
                            beta=fragile[j],variance_ratio=uncertainty(fragile_y[:,j])**2/
                            uncertainty(paired[:,j])**2))
                for count in sizes:
                    for idx,method in enumerate(METHODS):
                        pair = idx%2
                        sample = paired[:count//2] if pair else raw[:count]
                        beta = pilot[n][pair] if idx>=2 else np.zeros(4)
                        y = estimate(sample,beta)
                        elapsed = timed(o,n,count,method,beta,case,rep)
                        for j,key in enumerate(FIELDS):
                            ref = refs[key]
                            value = y[:,j]
                            mu,se = value.mean(),uncertainty(value)
                            resolved = np.ptp(sample[:,j])>0 or label=='zero'
                            half = 1.96*se if resolved else np.nan
                            rows.append(dict(case=label,rep=rep,steps=n,paths=count,method=method,
                                units=len(value),beta=beta[j],estimate=mu,se=se,
                                lo=mu-half,hi=mu+half,resolved=resolved,covered=bool(resolved and
                                abs(mu-ref['scalar'])<=half+1e-10),seconds=elapsed,
                                variance_seconds=se**2*elapsed,pilot_all_levels_seconds=pilot_wall,
                                **ref,**{k+'_gap':mu-ref[k] for k in ('scalar','guarded','pde')}))
                            tag = count,method,key
                            if tag in previous:
                                change = value-previous[tag]
                                diffs.append(dict(case=label,rep=rep,steps=n,paths=count,method=method,
                                    quantity=key,change=change.mean(),paired_se=uncertainty(change)))
                            previous[tag] = value
            rng = generator('bump',rep,case)
            growth = evolve(o,rng.standard_normal((256,2,8192)))[0]
            for sign in (1,-1):
                def payoff(s):
                    return np.exp(-o.r*o.t)*np.maximum(sign*(s*growth-o.strike),0.)
                h = o.spot*1e-5
                gap = (payoff(o.spot+h)-payoff(o.spot-h))/(2*h)-contributions(o,growth)[:,2+(sign<0)]
                bumps.append(dict(case=label,rep=rep,sign=sign,paths=len(growth),gap=gap.mean(),se=uncertainty(gap)))
    data = pd.DataFrame(rows)
    moment = pd.DataFrame(moments)
    bump = pd.DataFrame(bumps)
    keys = ['case','steps','paths','method','quantity']
    efficiency = data.groupby(keys).agg(mean=('estimate','mean'),coverage=('covered','sum'),
        resolved=('resolved','sum'),runs=('rep','size'),mean_variance=('se',lambda x:(x*x).mean()),
        cost=('variance_seconds','mean'),seconds=('seconds','median'),gap=('scalar_gap','mean'),
        replicate_se=('estimate','sem')).reset_index()
    join = ['case','steps','paths','quantity']
    baseline = efficiency[efficiency.method=='plain'][join+['cost','mean_variance']]
    efficiency = efficiency.merge(baseline,on=join,suffixes=('','_plain'),validate='many_to_one')
    for col in ('cost','mean_variance'):
        efficiency[col+'_ratio'] = efficiency[col+'_plain']/efficiency[col].replace(0,np.nan)
    adverse = pd.DataFrame(checks)
    checks = dict(grid=len(data)==(12+4)*16*PLAN['replicates'],
        unique=not data.duplicated(keys+['rep']).any(),
        finite=np.isfinite(data[['estimate','se','scalar','guarded']]).all().all(),
        deterministic=bool((data[data.case=='zero'].beta==0).all() and
                           data[data.case=='zero'].scalar_gap.abs().max()<1e-8),
        bump=bool((bump.gap.abs()<=5*bump.se+1e-8).all()),
        discounted_spot=bool(~moment[moment.quantity=='discounted_spot'].flag.any()),
        paired=bool((data.units*(1+data.method.isin(['antithetic','combined']).astype(int))==data.paths).all()))
    efficiency['one_off_cost'] = efficiency.cost
    adjusted = efficiency.method.isin(['combined','control'])
    efficiency.loc[adjusted,'one_off_cost'] += (efficiency.mean_variance*
        data.groupby(keys).pilot_all_levels_seconds.mean().reindex(pd.MultiIndex.from_frame(efficiency[keys])).to_numpy())[adjusted]
    efficiency['one_off_ratio'] = efficiency.cost_plain/efficiency.one_off_cost.replace(0,np.nan)
    parent = ROOT/'runs/preparation/08_mc'
    parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=parent) as tmp:
        for key,frame in [('adverse',adverse),('moments',moment),('mc_intervals',data),('efficiency',efficiency),
                          ('refinement',pd.DataFrame(diffs)),('bumps',bump),('checks',pd.DataFrame([checks]))]:
            frame.to_csv(Path(tmp)/(key+'.csv'),index=False)
        paths = [ROOT/'config/mc08.json',*sorted((ROOT/'src/spxv2').glob('mc*.py')),
                 *[ROOT/'src/spxv2'/f for f in ('pde.py','heston_cases.py','heston_scalar.py','heston_batch.py')],
                 *Path(tmp).glob('*.csv')]
        receipt = Path(tmp)/'receipt.json'
        receipt.write_text(json.dumps({p.name:digest(p) for p in paths},sort_keys=True))
        folder = parent/digest(receipt)
        Path(tmp).rename(folder)
    return data,moment,efficiency,pd.DataFrame(diffs),bump,checks,folder
