"""Read-only evidence and adverse checks for notebook 22. No pricing or fitting. Codex assisted."""
from datetime import date,datetime
from hashlib import sha256
from itertools import combinations
import json
from math import comb

import duckdb
import numpy as np
import pandas as pd
from spxv2.stage import ROOT,digest
from spxv2.mlp_design import paired_rows,check_development,fit_scaler
from spxv2.synthetic_design import input_hash,CFG
from spxv2.quotes import parity_demo
from spxv2.splits import check_disjoint
from spxv2.market_forward import temporal_guard
from spxv2.hedge_ledger import tail
from release14 import MANIFEST,verify
from regime20 import validate as validate_vix
from shap21 import NAMES, explain

E=ROOT/'evidence'
G1='22014c4eb8f2056f676000f114d519e557d608820ce054f8e58ee15c6540a415'


def load_npz(path):
    with np.load(E/path,allow_pickle=False) as z:
        return dict(z)


def read_json(path):
    return json.loads((E/path).read_text())


def check_bytes(data,expected):
    if sha256(data).hexdigest()!=expected:
        raise ValueError('Digest mismatch')


def path_ids(seeds,path):
    if len(seeds)!=len(path) or len(set(zip(seeds,path)))!=len(path):
        raise ValueError('Duplicate or missing trajectory ID')


def split_rows(part,name,stop=None):
    return paired_rows(*(part[k][:stop] for k in ('X','group','pair')),name)


def development():
    """Trace every saved label batch. Reconstruct only train-side scaling moments."""
    base=E/read_json('summary.json')['proof']
    ledger=json.loads((base/'ledger.json').read_text())
    if len(ledger['batches'])!=213 or ledger['proof']!=base.name:
        raise ValueError('Unexpected development batch ledger')
    all_rows={}
    for split in ('train','validation'):
        blocks=[]
        cursor=0
        for r in ledger['batches']:
            if r['split']!=split:
                continue
            if r['start']!=cursor or r['stop']<=cursor:
                raise ValueError('Overlapping or skipped batch')
            file=base/split/f"{cursor:05d}-{r['stop']:05d}.npz"
            if digest(file)!=r['sha256']:
                raise ValueError('Altered batch')
            with np.load(file,allow_pickle=False) as z:
                if (str(z['split'])!=split or str(z['proof'])!=base.name or
                        not np.array_equal(z['valid'][:,0],z['valid'][:,1]) or
                        z['valid'].sum()!=r['valid_sides'] or len(z['X'])!=r['stop']-cursor):
                    raise ValueError('Unpaired or misidentified batch')
                blocks.append({k:z[k] for k in ('X','group','cell','pair','valid')})
            cursor=r['stop']
        part={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
        if input_hash(part)!=ledger['inputs'][split]:
            raise ValueError('Design does not match saved inputs')
        all_rows[split]=part
    train,val=all_rows.values()
    pairs=split_rows(train,'train')
    check_development(pairs,split_rows(val,'validation'))
    selected=np.repeat(train['valid'].all(axis=1),2)
    scaler=fit_scaler(pairs['X'][selected],pairs['side'][selected])
    checks=read_json('mlp/checksums.json')
    if set(checks)!={f'{j:02d}.npz' for j in range(1,20)}:
        raise ValueError('Invalid trial inventory')
    for name,sha in checks.items():
        check_bytes((E/'mlp'/name).read_bytes(),sha)
        z=load_npz('mlp/'+name)
        if (int(z['best_epoch'])!=1+z['history'][:,2].argmin() or z['rehearsal'] or
                json.loads(str(z['config']))['id']!=int(name[:2])):
            raise ValueError('Wrong model identity or validation stopping point')
        if name=='14.npz':
            np.testing.assert_allclose(z['center'],scaler.center,atol=1e-12,rtol=1e-12)
            np.testing.assert_allclose(z['scale'],scaler.scale,atol=1e-12,rtol=1e-12)
    return all_rows


def release_checks(development_rows):
    release=verify()
    if digest(MANIFEST)!=G1:
        raise ValueError('Wrong freeze record')
    groups={'train':development_rows['train']}
    for name in ('validation','test','stress'):
        path=E/'14'/(name+'.npz')
        info=read_json('14/'+name+'.json')
        if info['sha256']!=digest(path) or info['model_sha256']!=release['files']['evidence/mlp/14.npz']:
            raise ValueError('Prediction or model drift')
        z=load_npz(path)
        if str(z['split'])!=name or z['pilot'] or input_hash(z)!=info['input_sha256']:
            raise ValueError('Wrong evaluation split or inputs')
        if name=='validation':
            prior=development_rows[name]
            for key in ('group','cell','pair'):
                np.testing.assert_array_equal(z[key],prior[key])
            # Recorded rate and carry draws differ in the last floating-point bits.
            np.testing.assert_array_equal(z['X'][:,[0,1,2,5,6,7,8,9]],prior['X'][:,[0,1,2,5,6,7,8,9]])
            np.testing.assert_allclose(z['X'][:,3:5],prior['X'][:,3:5],rtol=0,atol=np.finfo(float).eps)
        else:
            access=[json.loads(line) for line in (E/'14'/(name+'.access.jsonl')).read_text().splitlines()]
            if (len(access)!=1 or access[0]['release_sha256']!=G1 or access[0]['split']!=name or
                    datetime.fromisoformat(access[0]['opened_at'])<datetime.fromisoformat(release['released_at'])
                    or info['release_sha256']!=G1 or input_hash(z)!=release['inputs'][name]):
                raise ValueError('Unknown release or access chronology')
        groups[name]=z
    for key in ('group','pair'):
        check_disjoint({name:z[key] for name,z in groups.items()})
    states={name:set(map(tuple,z['X'][:,5:])) for name,z in groups.items()}
    check_disjoint(states)
    return {name:len(s) for name,s in states.items()}


def adverse(parts,vix):
    """Inject errors in copies, never mutate evidence on disk."""
    events=[]
    def reject(name,fn,exc=ValueError):
        try:
            fn()
        except exc as err:
            events.append((name,str(err)))
        else:
            raise ArithmeticError('Corruption accepted for '+name)
    train=split_rows(parts['train'],'train',16)
    val=split_rows(parts['validation'],'validation',16)
    check_development(train,val)
    broken={**val,'side':val['side'].copy()}
    broken['side'][1]=broken['side'][0]
    reject('Duplicated call in pair',lambda:check_development(train,broken))
    dup={**val,'group':train['group'].copy()}
    reject('Reused surface ID',lambda:check_development(train,dup))
    state={**val,'X':val['X'].copy()}
    state['X'][:,5:]=train['X'][:,5:]
    reject('Same parameters under a new ID',lambda:check_development(train,state))
    reject('Validation scaling',lambda:fit_scaler(val['X'],val['side'],split='validation'))
    reject('Reserved training input',lambda:split_rows(parts['validation'],'test',16))
    corrupted=bytearray((E/'mlp/14.npz').read_bytes())
    corrupted[-1]^=1
    reject('Altered network file',lambda:check_bytes(corrupted,read_json('mlp/checksums.json')['14.npz']))
    periods={'development':(2010,2019),'validation':(2020,2022),'test':(2023,2023)}
    reject('Development target crossing into validation',lambda:temporal_guard(
        date(2019,12,31),date(2020,1,2),None,periods),PermissionError)
    late=vix.copy()
    late.loc[0,'obs']=late.loc[0,'d']
    reject('Same-day VIX',lambda:validate_vix(late,vix.d))
    reject('Reused simulation ID',lambda:path_ids([1,1],[2,2]))
    reject('Overlapping quote keys',lambda:check_disjoint({'fit':[(1,2)],'score':[(1,2)]}))
    parity_demo(CFG['market'])
    events.append(('Changed score prices and reversed fit rows','Forward unchanged'))
    return pd.DataFrame(events,columns=['Injected condition','Observed control'])


def market_overlap():
    """Compare date and line across the two physical role files for every pretest month."""
    manifest=read_json('09/manifest.json')['files']
    counts=np.zeros(3,dtype=np.int64)
    with duckdb.connect(config={'threads':1,'memory_limit':'800MB'}) as db:
        for year in range(2010,2023):
            for month in range(1,13):
                key=f'{year}{month:02d}'
                for role in ('fit','score'):
                    name=f'inputs/{key}/{role}.parquet'
                    path=E/'09'/name
                    if digest(path)!=manifest[name]:
                        raise ValueError('Unverified panel '+name)
                    db.read_parquet(str(path)).create_view(role+'_panel',replace=True)
                counts+=db.execute("""select
                    (select count(*) from fit_panel),
                    (select count(*) from score_panel),
                    (select count(*) from fit_panel semi join score_panel using(d,line))""").fetchone()
    np.testing.assert_array_equal(counts,[10850091,4948431,0])
    return counts


def restrictions():
    rows=[]
    for split in ('validation','test','stress'):
        z=load_npz('14/'+split+'.npz')
        saved=read_json('14/'+split+'.json')['methods']
        X=z['X']
        stock=X[:,0]*np.exp(-X[:,4]*X[:,2])
        bond=X[:,1]*np.exp(-X[:,3]*X[:,2])
        phi=np.array([1,-1])
        lo=np.maximum(phi*(stock-bond)[:,None],0)
        hi=np.column_stack([stock,bond])
        slope=stock/X[:,0]
        for index,engine in enumerate(('scalar','guarded','mlp')):
            value,delta=z['prediction'][:,index].transpose(2,0,1)
            vdist=np.maximum(0,np.maximum(lo-value,value-hi))
            ddist=np.maximum(0,np.maximum(-phi*delta,phi*delta-slope[:,None]))
            cp=abs(value[:,0]-value[:,1]-(stock-bond))
            cd=abs(delta[:,0]-delta[:,1]-slope)
            counts=[int((x>tol).sum()) for x,tol in zip((vdist,ddist,cp,cd),(1e-4,1e-6,1e-4,1e-6))]
            expected=[saved[engine][k] for k in ('price_violations','delta_violations','price_parity_failures','delta_parity_failures')]
            if counts!=expected:
                raise ArithmeticError('Financial diagnostic mismatch')
            rows.append([split,engine,np.isfinite(value).sum(),*counts,np.nanmax(vdist),np.nanmax(ddist),np.nanmedian(cp),np.nanmedian(cd)])
    return pd.DataFrame(rows,columns=['Split','Engine','Finite','Price','Delta','Parity P','Parity D','Max price excess','Max delta excess','Median parity P','Median parity D'])


def interactions():
    """Exploratory pair interaction index using saved coalition values for absolute errors."""
    z=load_npz('shap21.npz')
    values=z['values'].swapaxes(0,1)
    phi=explain(values)
    residual=abs(phi.sum(axis=0)-values[-1]+values[0]).max()
    rows=[]
    n=len(NAMES)
    for i,j in combinations(range(n),2):
        a,b=1<<i,1<<j
        effect=np.zeros_like(values[0])
        for s in range(1<<n):
            if s&(a|b):
                continue
            w=1/((n-1)*comb(n-2,s.bit_count()))
            effect+=w*(values[s|a|b]-values[s|a]-values[s|b]+values[s])
        avg=np.abs(effect.mean(axis=1)).mean(axis=(0,1))
        separate=np.abs(effect).mean(axis=(0,2))
        for q,name in enumerate(('price','delta')):
            rows.append([name,NAMES[i],NAMES[j],avg[q],*separate[:,q]])
    return residual,pd.DataFrame(rows,columns=['Target','First','Second','Mean absolute','Half A','Half B'])
