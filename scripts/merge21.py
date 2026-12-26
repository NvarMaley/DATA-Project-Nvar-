"""Validate all coalition games and compare against archived scalar errors. Codex assisted."""
import numpy as np
from shap21 import sample,explain,DEST,ROOT

def build():
    x,bg,target,draw=sample()
    games=[]
    retries=[]
    for j in range(120):
        with np.load(DEST/f'{j:03d}.npz',allow_pickle=False) as z:
            assert z['job']==j and z['values'].shape==(5,64,2,2,2)
            np.testing.assert_array_equal(z['ids'],target[j*5:(j+1)*5])
            np.testing.assert_array_equal(z['background'],draw)
            games.append(z['values'])
            retries.extend(z['retries'])
    values=np.concatenate(games)
    assert np.isfinite(values).all() and values.min()>=0
    np.testing.assert_allclose(values[:,0],np.broadcast_to(values[0,0],values[:,0].shape),rtol=0,atol=1e-9)
    np.testing.assert_allclose(values[:,-1,0],values[:,-1,1],rtol=0,atol=1e-9)
    with np.load(ROOT/'evidence/14/validation.npz',allow_pickle=False) as a:
        np.testing.assert_allclose(a['X'][target],x,rtol=0,atol=1e-14)
        valid=a['valid'][target,0]
        differences=abs(a['prediction'][target,2]-a['prediction'][target,0])
        np.testing.assert_allclose(values[:,-1,0][valid],differences[valid],atol=1e-7,rtol=1e-8)
    phi=explain(values.swapaxes(0,1))
    print('Averaged absolute contributions',np.abs(phi.mean(axis=2)).mean(axis=(1,2)))
    print('Retries',sum(retries),'scalar check',int(valid.sum()))
    np.savez_compressed(ROOT/'evidence/shap21.npz',values=values,ids=target,background=draw,retries=retries)
if __name__=='__main__':
    build()
