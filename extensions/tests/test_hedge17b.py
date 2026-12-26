"""Invented controls only. No calibrated path generation, pricing or training."""
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import hedge17b as h

ROW = dict(date='2011-01-03',group=0,params=[.04,1.2,.05,.5,-.6])


def panel(k,p,r,q,seed,count):
    """Identical invented paths with known forward differences and negative raw variance."""
    spots = np.broadcast_to(k+np.arange(31,dtype=float),(count,31))
    raw = np.full_like(spots,.04)
    raw[:,12] = -.001
    yield 30,spots,raw


def net(x,side):
    return np.ones(len(x)),np.full(len(x),.55)


def ordinary(o,cc):
    # dV/dv = 5,000, so the projection becomes negative. Never clip.
    return 8+5000*o.v0, .5, 0


def fast(options,cc):
    values = [dict(valid=True,delta=.5) for o in options]
    if len(options)==1:
        return values,[],0.
    values[0]['valid']=False
    return values,[('0','failed'),('1','tight')],0.


def encoded(data,status='ok',i=0):
    meta = dict(h.identity(i),status=status,gate='gate',date=ROW['date'],group=0,
                seconds=1.,compile_seconds=.25,compiler='fixture',environment={})
    buf = io.BytesIO()
    np.savez_compressed(buf,**data,meta=h.encode(meta).decode())
    with np.load(io.BytesIO(buf.getvalue()),allow_pickle=False) as z:
        return dict(z)


class HedgeControls(unittest.TestCase):
    def test_index(self):
        keys = [h.identity(i) for i in range(3600)]
        self.assertEqual(len({(r['block'],r['seed']) for r in keys}),3600)
        self.assertEqual(keys[-1],dict(job=3599,index=29,stream=2,block=39,seed=571189))
        self.assertEqual(h.identity(120)['seed'],571103)
        for i in (-1,3600,True):
            with self.assertRaises(ValueError):
                h.identity(i)

    def test_retry_rule(self):
        bad = dict(warnings=['warning'],price=8.,delta=.3)
        ok = dict(warnings=[],price=8.,delta=.3)
        with patch.object(h,'adaptive',side_effect=[bad,ok,bad,bad]) as fn, patch.object(h,'legal',return_value=True):
            self.assertEqual(h.price(None,None),(8.,.3,1))
            self.assertEqual(h.price(None,None)[2],2)
            self.assertEqual([c.kwargs['tight'] for c in fn.call_args_list],[False,True]*2)

    def test_account_and_projection(self):
        with patch.object(h,'coupled_paths',panel),patch.object(h,'price',ordinary),patch.object(h,'guarded',fast):
            status,data = h.compute(0,ROW,None,net)
        z = encoded(data,status)
        h.validate(z,0,'gate',ROW)
        self.assertTrue(data['zero'][:,12].all())
        self.assertTrue(data['outside'][:,-6:].all())
        self.assertTrue(np.isnan(data['loss'][1,0]))
        self.assertEqual(data['flags'][1,1,1],1)
        np.testing.assert_allclose(data['loss'][0,1:],data['loss'][1,1:])
        self.assertLess(data['bump_diff'].max(),1e-9)
        # Independent forward cash recurrence for the negative projection.
        s=h.K+np.arange(31)
        growth=np.exp(h.RATE/365)
        cash=208.
        fee=prev=0.
        for t in range(30):
            held=.5-1500/s[t]
            trade=s[t]*(held-prev)
            cash=(cash-trade)*growth+s[t]*held*h.CARRY/365
            fee=(fee+abs(trade)*.0001)*growth
            prev=held
        fee+=abs(prev)*s[-1]*.0001
        for k in (3,4):
            np.testing.assert_allclose(data['fees'][k],100*fee,rtol=0,atol=1e-6)
            np.testing.assert_allclose(data['loss'][k],100*(30-cash-prev*s[-1]+fee),rtol=0,atol=1e-6)
        for key,ix in [('loss',(1,0)),('flags',(3,2,3)),('error',1),('path',1)]:
            copy = dict(z)
            copy[key]=z[key].copy()
            copy[key][ix]=2 if key=='flags' else 500.
            with self.assertRaises((AssertionError,ValueError)):
                h.validate(copy,0,'gate',ROW)

    def test_missing_base_and_one_sided_bump(self):
        def fixture(o,cc):
            if o.name=='7' and o.t==1/365:
                return np.nan,np.nan,2
            if o.name=='8' and o.t==1/365 and abs(o.v0-.040001)<1e-10:
                return np.nan,np.nan,2
            return ordinary(o,cc)
        with patch.object(h,'coupled_paths',panel),patch.object(h,'price',fixture),patch.object(h,'guarded',fast):
            status,data=h.compute(3599,ROW,None,net)
        z=encoded(data,status,3599)
        h.validate(z,3599,'gate',ROW)
        np.testing.assert_array_equal(z['path'],np.arange(9750,10000))
        np.testing.assert_array_equal(np.isnan(z['loss'][:,7]),[True,False,False,True,True])
        np.testing.assert_array_equal(np.isnan(z['loss'][:,8]),[False,False,False,True,False])
        self.assertEqual(np.isnan(z['bump_diff']).sum(),2)

    def test_failures_are_missing(self):
        with patch.object(h,'price',return_value=(np.nan,np.nan,2)):
            status,data = h.compute(0,ROW,None,None)
        self.assertEqual(status,'invalid_premium')
        h.validate(encoded(data,status),0,'gate',ROW)
        self.assertTrue(np.isnan(data['loss']).all())
        with patch.object(h,'price',ordinary),patch.object(h,'coupled_paths',side_effect=ArithmeticError()):
            status,data = h.compute(0,ROW,None,None)
        self.assertEqual(status,'simulation_failure')
        h.validate(encoded(data,status),0,'gate',ROW)
        self.assertTrue(np.isnan(data['fees']).all())
        with self.assertRaises(ValueError):
            h.validate(encoded(data,status),0,'different',ROW)

    def test_gate_integrity(self):
        dates = [dict(ROW,date=f'2011-01-{i+1:02d}',group=i//10) for i in range(30)]
        fake = {'evidence/mlp/14.npz':'f6c0ec4a8ed47d3563b748c82a2591511749b5cb2e61933e9b7905834e1f27db'}
        def read():
            raw=h.encode(dict(dates=dates,source=fake))
            with patch.object(Path,'read_bytes',return_value=raw),patch.object(h,'source',return_value=fake):
                with self.assertRaises(ValueError):
                    h.read_gate('fixture','wrong')
                return h.read_gate('fixture',h.sha256(raw).hexdigest())
        self.assertEqual(len(read()),30)
        dates[3]=dates[0]
        with self.assertRaises(ValueError):
            read()


if __name__=='__main__':
    unittest.main()
