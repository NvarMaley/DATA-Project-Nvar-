"""Deterministic stratified selection for exploratory chapter 17b. OpenAI Codex assisted.

This selection deliberately has no input from any search or attribution outcome.
The scheduling rule is enforced outside the scientific calculation.
"""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from gp_core import ROOT, EXT, digest, encode, publish, local

OUT = EXT/'evidence/17b'
PINS = {
    'evidence/G1/release.json':'22014c4eb8f2056f676000f114d519e557d608820ce054f8e58ee15c6540a415',
    'evidence/01/calendar.csv':'d219c1d3c217e5180066b5284bcfbf850a02b0a97110797ea8baa015a9c6426f',
    'evidence/calibration/fits.csv':'fae28fcfaec7c6f6f910878448ad1641739b79c061d0039cf3ec5a49828e8c8c',
    'evidence/09/regime.csv':'be043c229da193d62f13440c7d21d9aae632be456d2844cf05525d0266af843e',
    'extensions/inputs/20b/vix_cboe.csv':'88988634ae8a9a98aea1e99396e1cc4c6bb1433e759f622ddd6a71e375deb976',
    'config/acceptance.json':'a0dc83b8cfc24232e828ecd2b1bda579dfc725fcbbc7f9c8deb2930b594e4177',
    'evidence/mlp/14.npz':'f6c0ec4a8ed47d3563b748c82a2591511749b5cb2e61933e9b7905834e1f27db'}
ORDER = ['v0','kappa','theta','xi','rho']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(name):
    with (ROOT/name).open(newline='') as file:
        return list(csv.DictReader(file))


def group(value):
    if not np.isfinite(value):
        return -1
    return 0 if value < 20 else 1 if value < 30 else 2


def sample(pool):
    selected = []
    for g in range(3):
        dates = sorted(x for x,v in pool.items() if v['group'] == g)
        require(len(dates)>=10, 'Empty time stratum')
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([571071,g])))
        for h,block in enumerate(np.array_split(dates,10)):
            day = str(rng.choice(block))
            selected.append(dict(pool[day],date=day,stratum=h,size=len(block)))
    selected.sort(key=lambda r:r['date'])
    for d,r in enumerate(selected):
        r['seeds'] = [571100+3*d+j for j in range(3)]
    return selected


def receipt(day,engine,record):
    with ZipFile(ROOT/'evidence/09/receipts'/(day[:7].replace('-','')+'.zip')) as z:
        name = f'{engine}/{day}.json.gz'
        require(z.namelist().count(name)==1,'Ambiguous receipt')
        raw = z.read(name)
    require(sha256(raw).hexdigest()==record['sha256'],'Receipt mismatch')
    doc = json.loads(gzip.decompress(raw))
    require((doc['status'],doc['engine'],doc['date'],doc['variant'])==
            ('converged',engine,day,'base'),'Wrong calibration')
    require(doc['params']==[float(record[k]) for k in ORDER],'Parameter mismatch')


def design(full):
    import hedge17b
    for k,v in PINS.items():
        require(digest(ROOT/k)==v,k)
    release = json.loads((ROOT/'evidence/G1/release.json').read_text())
    for k,v in release['files'].items():
        require(digest(ROOT/k)==v,k)
    config = json.loads((ROOT/'config/acceptance.json').read_text())
    require(config['parameter_order']==ORDER,'Wrong parameter order')
    cal = [r['day'] for r in rows('evidence/01/calendar.csv')
           if r['status']!='off_calendar' and '2010-01-01'<=r['day']<'2023-01-01']
    require(len(cal)==3272 and sorted(set(cal))==cal,'Unexpected session inventory')
    data = rows('extensions/inputs/20b/vix_cboe.csv')
    vix = {r['DATE']:float(r['CLOSE']) for r in data}
    require(len(vix)==len(data),'Duplicate VIX observation')
    raw = rows('evidence/calibration/fits.csv')
    fits = {(r['date'],r['engine']):r for r in raw}
    require(len(raw)==len(fits)==2*len(cal),'Duplicate or missing fit')
    pool, counts = {}, Counter()
    previous = dict(zip(cal,['2009-12-31']+cal[:-1]))
    for day,prior in previous.items():
        value = vix.get(prior,np.nan)
        g = group(value)
        pair = [fits[day,e] for e in ('scalar','guarded')]
        statuses = [r['status'] for r in pair]
        eligible = g>=0 and statuses==['converged','converged']
        if eligible:
            eligible = all(config['bounds'][k][0]<=float(r[k])<=config['bounds'][k][1]
                           for r in pair for k in ORDER)
        counts[int(day[:4]),g,*statuses,eligible] += 1
        if eligible:
            pool[day] = dict(prior=prior,vix=value,group=g,params=[float(pair[1][k]) for k in ORDER],
                             hashes={r['engine']:r['sha256'] for r in pair})
    audit = rows('evidence/09/regime.csv')
    require([r['d'] for r in audit]==[d for d in cal if d>='2020-01-01'],'Regime dates')
    old = [float(r['lag_vix']) for r in audit]
    now = [vix[previous[r['d']]] for r in audit]
    delta = [sum(r['obs']!=previous[r['d']] for r in audit),
             sum(x!=y for x,y in zip(old,now)),sum(group(x)!=group(y) for x,y in zip(old,now))]
    require(delta==[7,5,0],'VIX alignment changed')
    selected = sample(pool)
    if full:
        for r in selected:
            for e in ('scalar','guarded'):
                receipt(r['date'],e,fits[r['date'],e])
    counts = [dict(year=y,group=g,scalar=s,guarded=t,eligible=b,count=n)
              for (y,g,s,t,b),n in sorted(counts.items())]
    return dict(stage='17b',dates=selected,coverage=counts,source=hedge17b.source(),
                inputs=PINS,plan=digest(EXT/'plans/17b.md'),selection=digest(Path(__file__)),
                analysis=digest(EXT/'scripts/merge17b.py'),lag_audit=delta,order=ORDER)


def verify(out=OUT,full=False):
    path = Path(out)/'gate.json'
    expected = design(full)
    require(path.read_bytes()==encode(expected),'Selection evidence changed')
    return expected


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=OUT)
    cli.add_argument('--verify',action='store_true')
    args=cli.parse_args()
    folder=local(args.out)
    if not args.verify:
        publish(folder/'gate.json',encode(design(True)))
    verify(folder,full=True)
    print('Verified 30 calibrations and 60 original fit receipts',digest(folder/'gate.json'))
