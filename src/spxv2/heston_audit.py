"""Numerical input controls for stage 06. OpenAI Codex assisted."""
from collections import Counter,defaultdict
from pathlib import Path
from time import perf_counter
from math import exp,log,sqrt,pi,isfinite,ceil
from hashlib import sha256
from dataclasses import replace,asdict
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from datetime import datetime, timezone
from itertools import product
import csv
import json
import platform
import sys
import numpy as np
import scipy
from .stage import ROOT,digest
from .black_scholes import Engine
from .heston_cases import BASE,TOL_P,TOL_D,NODES,LIMITS,SCALE,CONTROL,BUMPS,SEED,lock
from .heston_scalar import (ScalarCompiler,adaptive,raw_cf,ode_transform,affine,
                            mean_variance,scalar_python,deterministic,discounted)
from .heston_batch import fixed,guarded,legal,rule,kernels


def differences(a,b):
    if any(v.get(k) is None or not isfinite(v[k]) for v in (a,b) for k in ('price','delta')):
        return None,None,True
    px,dl=abs(a['price']-b['price']),abs(a['delta']-b['delta'])
    return px,dl,px>TOL_P or dl>TOL_D


def streams(o):
    return o.name.split('_')[0]


def export(path,fields,rows):
    with path.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


def key_drift(x,y):
    if len(x)!=len(y):
        raise ValueError('Different shape')
    return sum(a['price']!=b['price'] or a['delta']!=b['delta'] for a,b in zip(x,y))


def hedge_loss(trade,initial,held,book,cost=.0001):
    """Short call, daily move, continuous reinvestment and liquidation of shares only."""
    if len(book)!=len(held) or len({o.name for o in held})!=len(held) or not held:
        raise ValueError('Unmatched path')
    losses=[]
    d=initial['delta']
    cash=initial['price']-d*trade.spot-cost*abs(d)*trade.spot
    for o,v in zip(held,book):
        elapsed=trade.t-o.t
        if elapsed<=0 or elapsed>=trade.t or o.strike!=trade.strike or o.side!='C' or o.r!=trade.r or o.q!=trade.q:
            raise ValueError('Not an open, matched hedge')
        if not isfinite(v['price']) or not isfinite(d):
            raise ValueError('Cannot discard non-finite path')
        equity=d*o.spot*exp(trade.q*elapsed)
        pnl=cash*exp(trade.r*elapsed)+equity-v['price']-cost*abs(equity)
        losses.append(-100*pnl)
    return np.array(losses)


def expected_shortfall(losses,level):
    x=np.asarray(losses,float)
    if x.ndim!=1 or not x.size or not np.isfinite(x).all() or not 0<level<1:
        raise ValueError('Missing loss mass')
    n=(1-level)*len(x)
    whole=int(n)
    rest=n-whole
    ordered=np.sort(x)[::-1]
    return float((sum(ordered[:whole])+rest*ordered[whole])/n)


def ode_controls(rows,folder):
    stack={}
    for o in rows:
        stack.setdefault(o.surface(),o)
    records=[]
    for o in stack.values():
        drift=log(o.spot)+(o.r-o.q)*o.t
        target=exp(drift)
        for j in (0,1):
            for u in (0.,1e-7,1.,7.,29.):
                z=u-1j*j
                closed,den=affine(o,z,0)
                direct=ode_transform(o,z)
                source=raw_cf(o,z)/np.exp(1j*z*drift)
                independent=abs(source-direct)
                numeraire=abs(np.exp(affine(o,u,j)[0])-direct)
                identity=abs(raw_cf(o,z)/(target if j else 1)-1) if u==0 else 0.
                # Compare the true zero endpoint with the limiting direction.
                zero=abs(scalar_python(o,j)(0)-scalar_python(o,j)(1e-7))
                records.append([o.name,j,u,independent,numeraire,identity,zero,abs(den),np.angle(den)])
    export(folder/'riccati.csv','id measure u ode_error share_error moment_error zero_error modulus angle',records)
    peaks=[float(max(r[j] for r in records)) for j in (3,4,5,6)]
    if not np.isfinite(peaks).all() or max(peaks)>2e-8:
        raise ValueError('Affine and ODE mismatch: '+str(peaks))
    return dict(calls=len(records),surfaces=len(stack),peaks=peaks,
                min_modulus=float(min(r[-2] for r in records)),negative_shift=sum(o.kappa<o.rho*o.xi for o in stack.values()),
                zero_shift=sum(o.kappa==o.rho*o.xi for o in stack.values()))


def compile_reference(rows,driver,folder,label):
    tick=perf_counter()
    evidence=[]
    for o in rows:
        evidence.append(adaptive(o,driver))
    elapsed=perf_counter()-tick
    export(folder/(label+'.csv'),'id price delta cap work panel64_128 panel128_256 residual error_px error_delta modulus warnings message',
            [[o.name,v['price'],v['delta'],v['cap'],v['neval'],v['tail64'],v['tail128'],v['residual'],
              v['error_price'],v['error_delta'],v['end_modulus'],'|'.join(v['warnings']),json.dumps(v['messages'])]
             for o,v in zip(rows,evidence)])
    return evidence,elapsed


def bump_study(rows,driver,reference,folder):
    """Each finite difference calls a new scalar inversion with unchanged K and economic parameters."""
    checks=[]
    for i,(o,r) in enumerate(zip(rows,reference)):
        values=[]
        for h in BUMPS:
            left=adaptive(o,driver,shift=-h)
            right=adaptive(o,driver,shift=h)
            numerical=(right['price']-left['price'])/(2*o.spot*h)
            values.append((numerical,bool(left['warnings'] or right['warnings'])))
        extrapolated=(25*values[-1][0]-values[-2][0])/24
        for h,(v,warning) in zip(BUMPS,values):
            checks.append([o.name,streams(o),h,r['delta'],v,abs(r['delta']-v),warning,extrapolated,abs(extrapolated-r['delta'])])
    export(folder/'bumps.csv','id family step analytic central absolute warning richardson richardson_gap',checks)
    return checks


def sensitivities(rows,scalar,compiler,folder):
    """Save raw results before repair and record every fallback."""
    captures={}
    ledger=[]
    summaries=[]
    hit=set()
    for n,limit in [*product(NODES,LIMITS),CONTROL]:
        tick=perf_counter()
        grid=fixed(rows,n,limit)
        elapsed=perf_counter()-tick
        if (n,limit) in [(256,400),(512,800),CONTROL]:
            captures[n,limit]=grid
        for idx,(o,a,b) in enumerate(zip(rows,grid,scalar)):
            px,dl,fail=differences(a,b)
            if fail or not a['valid']:
                hit.add(idx)
            ledger.append([o.name,streams(o),n,limit,a['price'],a['delta'],px,dl,fail,
                          a['valid'],a['branch'],a['envelope'],a['margin'],a['jumps']])
        section=ledger[-len(rows):]
        summaries.append([n,limit,len(section),sum(x[8] for x in section),sum(not x[9] for x in section),
                          max(x[6] for x in section if x[6]!=None),max(x[7] for x in section if x[7]!=None),
                          sum(x[8] for x in section if x[1]=='fixture'),sum(x[8] for x in section if x[1]=='corner'),elapsed])
    export(folder/'grid.csv','id family n cutoff price delta price_error delta_error breach valid kind tail denominator jumps',ledger)
    export(folder/'settings.csv','n cutoff n_states breach illegal peak_price peak_delta fixtures box wall_seconds',summaries)
    routine,falls,tguard=guarded(rows,compiler,captures[512,800],captures[256,400])
    stronger,ef2,ts=guarded(rows,compiler,captures[1024,1600],captures[512,800],True)
    return captures,routine,stronger,falls,ef2,summaries,hit


def pilot(held,compiler,folder,contract):
    trade=replace(contract,name='premium_30',strike=2500.,t=30/365,side='C')
    data=[trade]+held
    oracle=[adaptive(o,compiler) for o in data]
    primary=fixed(data,256,400)
    candidate=fixed(data,512,800)
    replay=fixed(data,1024,1600)
    common,log1,_=guarded(data,compiler,candidate,primary)
    careful,log2,_=guarded(data,compiler,replay,candidate,True)
    for m,o in enumerate(data):
        if o.name!=f'hedge_{m-1:03d}' and m:
            raise ValueError('Shock ordering')
    violations=[]
    for row,truth in zip(data,oracle):
        if truth['warnings'] or not legal(row,truth['price'],truth['delta']):
            violations.append(row.name)
    if violations:
        raise ArithmeticError('Inspect failed paths before computing any ES')
    methods=dict(scalar=oracle,coarse=primary,raw=candidate,guarded=common,tight_raw=replay,guarded_tight=careful)
    for n,cutoff in product(NODES,LIMITS):
        if (n,cutoff) not in ((256,400),(512,800)):
            methods[f'raw_{n}_{cutoff}']=fixed(data,n,cutoff)
    lines=[]
    all_losses={}
    summaries=[]
    es=[]
    unresolved=set()
    for method,values in methods.items():
        if len(values)!=len(data):
            raise ArithmeticError('Missing portfolio status')
        for index,(o,record,ref) in enumerate(zip(data,values,oracle)):
            if not record.get('valid',True) or differences(record,ref)[2] or ref['warnings']:
                unresolved.add(index)
    if any(not rec['valid'] for rec in common+careful):
        raise ArithmeticError('Do not condition ES on coverage')
    retests=[]
    for index in sorted(unresolved):
        row=data[index]
        independent=adaptive(row,None,tight=True)
        ep,ed,bad=differences(independent,oracle[index])
        retests.append([row.name,independent['price'],independent['delta'],ep,ed,
                        independent['cap'],len(independent['messages']),bad])
    export(folder/'pilot_reruns.csv','id price delta price_gap delta_gap cutoff warnings breach',retests)
    if any(x[-1] or x[-2] for x in retests):
        raise ArithmeticError('Portfolio reference ambiguity')
    companion=[]
    flagged=[]
    for method,values in methods.items():
        if any(r['price'] is None or not isfinite(r['price']) for r in values):
            raise ArithmeticError('Unpriced book. Keep all paths.')
        loss=hedge_loss(trade,values[0],held,values[1:])
        all_losses[method]=loss
        same=hedge_loss(trade,dict(values[0],price=oracle[0]['price']),held,values[1:])
        base_losses=all_losses['scalar']
        if len(same)!=len(base_losses) or not np.isfinite(same).all():
            raise ValueError('Reduced sample')
        unsupported=sum(not legal(x,y['price'],y['delta']) for x,y in zip(data,values))
        for level in (.95,.975,.99):
            es_oracle=expected_shortfall(base_losses,level)
            with_common=expected_shortfall(same,level)
            companion.append([method,level,len(same),unsupported,es_oracle,with_common,with_common-es_oracle,
                            float(max(abs(same-base_losses)))])
        flagged.append([method,unsupported,*[int(not legal(o,y['price'],y['delta'])) for o,y in zip(data,values)]])
        diff=loss-all_losses['scalar']
        flags=0
        for i,(o,y,ref) in enumerate(zip(data,values,oracle)):
            ep,ed,breach=differences(y,ref)
            flags+=int(breach)
            lines.append([o.name,method,y['price'],y['delta'],ep,ed,breach,
                          loss[i-1] if i else None,diff[i-1] if i else None])
        order=np.argsort(-loss,kind='stable')
        rank=np.argsort(-all_losses['scalar'],kind='stable')
        summaries.append([method,len(data),len(loss),flags,float(max(np.abs(diff))),float(np.mean(diff)),
                        int(np.sum(order!=rank)),int(np.sum(order[:3]!=rank[:3]))])
        for level in (.95,.975,.99):
            base=expected_shortfall(all_losses['scalar'],level)
            risk=expected_shortfall(loss,level)
            size=int(ceil(round((1-level)*len(loss),12)))
            es.append([method,level,base,risk,risk-base,expected_shortfall(diff,level),
                       size,len(set(rank[:size])-set(order[:size]))])
    export(folder/'scenarios.csv','id method price delta price_error delta_error breach loss_usd loss_gap_usd',lines)
    export(folder/'tail_risk.csv','method level baseline alternative difference es_of_difference tail_keys departed',es)
    export(folder/'pilot.csv','method nodes paths breaches largest_change mean_change reranked changed_top3',summaries)
    export(folder/'pilot_fallback.csv','variant id reason elapsed supported cutoff evaluations',
       [[name,*row] for name,resp in [('guarded',log1),('guarded_tight',log2)] for row in resp])
    export(folder/'same_cash.csv','method level paths invalid baseline alternative difference peak_path_change',companion)
    export(folder/'invalid_by_method.csv','method total '+' '.join(o.name for o in data),flagged)
    return dict(populations=summaries,es=es,fallback=[len(log1),len(log2)],
             common_cash=companion,unacceptable={x[0]:x[1] for x in flagged},
             stricter_pilot=len(retests),pilot_residuals=[max(t[j] for t in retests) for j in (3,4)])


def parity_controls(rows,values,folder,name):
    pairs=defaultdict(dict)
    for o,val in zip(rows,values):
        key=o.surface()+(o.strike,)
        if o.side in pairs[key]:
            raise ValueError('Duplicate parity side')
        pairs[key][o.side]=(o,val)
    logbook=[]
    for key,items in pairs.items():
        if set(items)!={'C','P'}:
            raise ValueError('Incomplete parity')
        o,c=items['C']
        p=items['P'][1]
        gap=abs(c['price']-p['price']-o.spot*exp(-o.q*o.t)+o.strike*exp(-o.r*o.t))
        dg=abs(c['delta']-p['delta']-exp(-o.q*o.t))
        logbook.append([o.name,gap,dg,legal(o,c['price'],c['delta']),legal(items['P'][0],p['price'],p['delta'])])
    export(folder/(name+'_parity.csv'),'call_id price_discrepancy delta_discrepancy call_ok put_ok',logbook)
    return dict(pairs=len(logbook),largest_price=max(r[1] for r in logbook),
             largest_delta=max(r[2] for r in logbook),failed=sum(r[1]>TOL_P or r[2]>TOL_D or not all(r[3:]) for r in logbook))


def limit_controls(rows,compiler,folder):
    vanilla=Engine()
    matrix=[]
    for pos in (0,96,224):
        for t in (0.,1e-8,1/365,30/365,1.):
            for k in (2300.,2500.,2700.):
                for side in ('C','P'):
                    for x in (0.,1e-6):
                        o=replace(rows[pos],t=t,strike=k,xi=x,side=side)
                        if t==0:
                            expectation=(max((o.spot-k)*(1 if side=='C' else -1),0),
                                   (1 if side=='C' else -1)*(.5 if k==o.spot else float((k<o.spot)==(side=='C'))))
                        else:
                            sigma=sqrt(mean_variance(o)/t)
                            expectation=vanilla.quote(o.spot,k,t,o.r,o.q,sigma,side)[:2]
                        p=adaptive(o,compiler,tight=True)
                        matrix.append([pos,t,k,side,x,abs(p['price']-expectation[0]),
                                    abs(p['delta']-expectation[1]),bool(p['warnings'])])
    export(folder/'limits.csv','surface T strike side xi price_error delta_error warning',matrix)
    special=replace(rows[0],spot=100.,strike=100.,r=.02,q=.02,t=.25,xi=0,kappa=0,v0=0.)
    both=[deterministic(replace(special,side=j)) for j in ('C','P')]
    if any(abs(v[1]-direction*.5*exp(-.02*.25))>1e-12 for v,direction in zip(both,(1,-1))):
        raise ArithmeticError('Zero variance kink')
    # Small positive expiry is evaluated separately where the scalar tail may be too wide.
    return dict(count=len(matrix),pure=sum(t[4]==0 for t in matrix),
                constant_price=max(t[5] for t in matrix if t[4]==0),
                constant_delta=max(t[6] for t in matrix if t[4]==0),
                near_price=max(t[5] for t in matrix if t[4] and t[1]>=1/365),
                near_delta=max(t[6] for t in matrix if t[4] and t[1]>=1/365),
                microtime_warnings=sum(t[7] for t in matrix),wing_unverified=sum(t[7] and t[1]>=1/365 for t in matrix))


def speed_pilot(rows,compiler,folder):
    """Diagnostics (stage 13 owns the registered benchmark)."""
    inputs=[x for x in rows[:352] if x.xi!=0]
    trials=[]
    for repetition in range(3):
        for choice in np.roll(['python','cpp','fixed','guard'],repetition):
            start=perf_counter()
            if choice in ('python','cpp'):
                output=[adaptive(x,compiler if choice=='cpp' else None) for x in inputs]
                falls=0
            elif choice=='fixed':
                output=fixed(inputs,512,800)
                falls=0
            else:
                output,logrows,_=guarded(inputs,compiler)
                falls=len(logrows)
            elapsed=perf_counter()-start
            trials.append([int(repetition),str(choice),len(inputs),elapsed,falls,sum(
                (not r.get('valid',True)) or bool(r.get('warnings',[])) for r in output)])
    export(folder/'development_clock.csv','rep method n seconds fallbacks errors',trials)
    return {name:float(np.median([r[3] for r in trials if r[1]==name])) for name in ['python','cpp','fixed','guard']}


def registration(folder):
    return {name:digest(Path(__file__).with_name(name)) for name in (
        'heston_cases.py','heston_scalar.py','heston_callback.cpp','heston_batch.py','heston_audit.py')}


def audit_heston():
    """Regenerate the synthetic evidence on every request. No market paths or calibrated inputs."""
    cases,held,receipt=lock()
    if json.loads((ROOT/'config/scope.json').read_text())['market_test_open'] is not False or json.loads(
         (ROOT/'config/comparisons.json').read_text())['test_access'] is not False:
        raise PermissionError('Restricted controls only')
    source=registration(BASE)
    if receipt!='dba9d82dc8c0f872e07339f3fd3a99c70b4834b3b05d9c76967f3fd0ea517264':
        raise ValueError('Investigate manifest drift')
    start=perf_counter()
    with TemporaryDirectory(dir=BASE) as tmp:
        folder=Path(tmp)
        scalar,pytime=compile_reference(cases,None,folder,'python')
        riccati=ode_controls(cases,folder)
        compiler=ScalarCompiler()
        compiled,ctime=compile_reference(cases,compiler,folder,'cpp')
        clocks=dict(cold_compile=compiler.cost,scalar=pytime,callback=ctime)
        maps,central,strict,events,strong,grid,flagged=sensitivities(cases,scalar,compiler,folder)
        if any(not r['valid'] for r in central+strict):
            export(BASE/'open_failures.csv','variant id reason elapsed supported cutoff evaluations',
                  [[k,*r] for k,log in [('guard',events),('tight',strong)] for r in log])
            raise ArithmeticError('Quarantined forward or hedge result. No downstream release.')
        bumps=bump_study(cases,compiler,scalar,folder)
        marked={i for i,x in enumerate(cases) if any(differences(a[i],scalar[i])[2] or
                bool(a[i].get('warnings')) for a in (central,strict,compiled,scalar))}
        marked.update(i for i,r in enumerate(bumps[::4]) if any(r[5]>TOL_D or r[6] for r in bumps[4*i:4*i+4]))
        marked.update(flagged)
        passing=[i for i in range(len(cases)) if i not in marked]
        flagged_before=len(marked)
        stricter=set(marked).union(passing[::31])
        order=np.random.default_rng(SEED).permutation(len(cases))
        mixed=[cases[int(i)] for i in order]
        mixedvals=fixed(mixed,512,800)
        back=[mixedvals[int(i)] for i in np.argsort(order)]
        drift=key_drift(back,maps[512,800])
        # Keep the raw run even if a strict re-evaluation later restores support.
        extra=[]
        final=[]
        exclusions=[]
        for i,o in enumerate(cases):
            ref=scalar[i]
            tighter=adaptive(o,None,tight=True) if i in stricter else None
            disagreements=[differences(x[i],ref) for x in [compiled,maps[256,400],maps[512,800],maps[1024,1600],central,strict]]
            bumped=bumps[4*i+3]
            reasons=[]
            if any(v['warnings'] or not legal(o,v['price'],v['delta']) for v in [ref,compiled[i]]):
                reasons.append('scalar')
            if any(disagreements[t][2] for t in (0,4,5)):
                reasons.append('engine')
            if bumped[5]>TOL_D or bumped[8]>TOL_D or any(r[6] for r in bumps[4*i:4*i+4]):
                reasons.append('bump')
            if tighter:
                ep,ed,failed=differences(tighter,ref)
                extra.append([o.name,i in marked,tighter['price'],tighter['delta'],ep,ed,tighter['cap'],
                              tighter['neval'],len(tighter['messages']),failed])
                if failed or tighter['warnings'] or not legal(o,tighter['price'],tighter['delta']):
                    reasons.append('strict_reference')
            if reasons:
                exclusions.append([o.name,'|'.join(reasons)])
            final.append([o.name,streams(o),o.side,o.kappa*2*o.theta-o.xi**2,
                   not bool(reasons),'|'.join(reasons),ref['price'],ref['delta'],compiled[i]['price'],compiled[i]['delta'],
                   central[i]['price'],central[i]['delta'],central[i]['branch'],strict[i]['price'],strict[i]['delta'],
                   strict[i]['branch'],*[z for triple in disagreements for z in triple[:2]]])
        export(folder/'reregister.csv','id triggered price delta price_gap delta_gap cutoff work warnings breach',extra)
        export(folder/'quarantine.csv','id cause',exclusions)
        export(folder/'accepted.csv','id family side feller_margin usable reasons python_price python_delta cpp_price cpp_delta guarded_price guarded_delta route strict_price strict_delta strict_route '+
            ' '.join(stage+'_'+field for stage in ('cpp','q256','q512','q1024','guard','strict') for field in ('price_gap','delta_gap')),final)
        export(folder/'fallback.csv','variant id reason elapsed supported cutoff evaluations',
               [[k,*r] for k,log in [('guard',events),('tight',strong)] for r in log])
        parity={name:parity_controls(cases,v,folder,name)
                for name,v in [('python',scalar),('cpp',compiled),('batch',central),('tight',strict)]}
        if drift or any(t['failed'] for t in parity.values()):
            raise ArithmeticError('Order, bounds or parity drift')
        pilot_result=pilot(held,compiler,folder,cases[6])
        limits=limit_controls(cases,compiler,folder)
        if limits['constant_price']>TOL_P or limits['constant_delta']>TOL_D or limits['near_price']>TOL_P or limits['near_delta']>TOL_D or limits['wing_unverified']:
            raise ArithmeticError('Deterministic limit')
        speed=speed_pilot(cases,compiler,folder)
        labels=[r for r in final if r[4]]
        report=dict(manifest=receipt,source=source,cases=len(cases),fixtures=352,box=243,box_sides=486,
              supported=len(labels),failed=len(exclusions),distinct=len(set(x.name for x in cases)),
              risk_production=False,test_access=False,profile='numerical inputs only',ledger=grid,order_drift=drift,
              cadence=clocks,diagnostic_time=speed,parity=parity,ode=riccati,limits=limits,
              max_callback_price=max(r[16] for r in final),max_callback_delta=max(r[17] for r in final),
              regular_max_price=max(r[24] for r in final),regular_max_delta=max(r[25] for r in final),
              strict_max_price=max(r[26] for r in final),strict_max_delta=max(r[27] for r in final),
              warnings=[sum(bool(x['warnings']) for x in table) for table in (scalar,compiled)],
              tail=[max(abs(x[k]) for x in scalar) for k in ('tail64','tail128','residual','end_modulus','error_price','cap')],
              bumps=[[v,sum(b[5]>TOL_D for b in bumps if b[2]==v),max(b[5] for b in bumps if b[2]==v)] for v in BUMPS],
              richardson=max(b[8] for b in bumps),reshot=[flagged_before,len(stricter)-flagged_before,len(extra)],
              retry_worst=[max(x[4] for x in extra),max(x[5] for x in extra)],
              fallback=[len(events),len(strong)],reasons=dict(Counter(r[1] for r in events)),
              feller=sum(2*x.kappa*x.theta<x.xi*x.xi for x in cases),
              peak_jumps=sum((x['jumps'] or 0) for x in maps[512,800]),
              hedge=pilot_result,clock_seconds=perf_counter()-start,
              environment=[compiler.compiler,sys.version.split()[0],np.__version__,scipy.__version__,platform.machine()])
        with (folder/'checks.csv').open('w',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['task','metric','evidence'])
            for name,fields in [('B04',['ode','limits','feller']),('B05',['cases','max_callback_price','max_callback_delta','tail','warnings','cadence']),
                ('B06',['fallback','order_drift','reasons','supported']),('B07',['ledger','bumps','reshot','parity','failed']),
                ('B08-pilot',['hedge','risk_production'])]:
                for field in fields:
                    writer.writerow([name,field,json.dumps(report[field])])
        (folder/'summary.json').write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))
        hashes={p.name:digest(p) for p in folder.iterdir()}
        if receipt!=lock()[2] or source!=registration(BASE):
            raise ValueError('Audit changed while running')
        key=sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
        target=BASE/key
        folder.replace(target)
        if any(digest(target/f)!=d for f,d in hashes.items()):
            raise ValueError('Evidence loss')
        (target/'receipt.json').write_text(json.dumps(hashes,indent=2))
        return report,target
