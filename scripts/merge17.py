"""Reassemble risk panels and verify every external scenario. OpenAI Codex assisted."""
import numpy as np
from risk17 import DEST, ROOT, parameters, outer

def build():
    params=parameters()
    rows=[]
    for j in range(120):
        with np.load(DEST/f'{j:03}.npz',allow_pickle=False) as z:
            row=dict(z)
        if row['job']!=j or row['nested'].shape!=(2,250,3,3) or row['prices'].shape!=(3,250,3):
            raise ValueError(f'Invalid block {j}')
        s,v=outer(j,params)
        np.testing.assert_allclose(row['spot'],s,atol=1e-9,rtol=1e-12)
        np.testing.assert_allclose(row['var'],v,atol=1e-12,rtol=1e-12)
        if not np.isfinite(row['nested']).all() or (row['nested']<0).any():
            raise ValueError('Invalid inner simulation')
        if rows:
            np.testing.assert_allclose(row['premium'],rows[0]['premium'],rtol=0,atol=1e-8)
        rows.append(row)
    data={k:np.concatenate([r[k] for r in rows],axis=int(k in ('prices','nested')))
          for k in ['spot','var','prices','nested']}
    for key in ('retry','fallback'):
        data[key]=np.stack([r[key] for r in rows])
    data.update(premium=rows[0]['premium'],params=params,ids=np.arange(30000))
    path=ROOT/'evidence/risk17.npz'
    with path.with_suffix('.pending').open('wb') as f:
        np.savez_compressed(f,**data)
    path.with_suffix('.pending').replace(path)
    print('Missing prices',np.isnan(data['prices']).sum(axis=1))
    print('Zero variance',np.sum(data['var']==0),'premium',data['premium'])
if __name__=='__main__':
    build()
