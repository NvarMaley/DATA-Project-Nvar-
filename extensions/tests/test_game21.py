"""Y01 and Y04 analytical controls. No project labels are used."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import game21 as game
import numpy as np
from spxv2.hedge_ledger import tail


class Controls(unittest.TestCase):
    def test_isolation(self):
        game.isolate()
        def invalid(reference,mask):
            return game.selectors(reference,mask if not mask&1 else mask|2)
        with self.assertRaises(ValueError):
            game.isolate(invalid)

    def test_additive(self):
        bits=(np.arange(16)[:,None]>>np.arange(4))%2
        v=bits@[1.,-3.,8.,0.]+50
        phi,interaction=game.explain(v)
        np.testing.assert_allclose(phi,[1,-3,8,0],atol=1.e-12)
        np.testing.assert_allclose(interaction,0.,atol=1.e-12)
        phi,interaction=game.explain(2*bits[:,0]*bits[:,1]+3*bits[:,2])
        np.testing.assert_allclose(phi,[1,1,3,0],atol=1.e-12)
        np.testing.assert_allclose(interaction,[2,0,0,0,0,0],atol=1.e-12)
        np.testing.assert_allclose(game.explain(bits.prod(1))[0],.25)
        with self.assertRaises(ValueError):
            game.explain(v[:-1])

    def test_endpoint(self):
        rng=np.random.default_rng(924)
        spots=2500*np.exp(.01*rng.normal(size=(8,11)))
        for shares in (np.zeros((8,10)),np.ones((8,10)),rng.normal(size=(8,10))):
            loss=100*(5-game.hedge(spots,shares)-9*np.exp(.03*10/365))
            np.testing.assert_allclose(loss,game.endpoint(spots,shares,9.,5.),atol=1.e-6,rtol=0)
        flat=np.full((8,11),2500.)
        expected=-2500*(1+game.FEE)*game.GROWTH**10+2500*(1-game.FEE)
        expected+=2500*game.CARRY*sum(game.GROWTH**np.arange(10))
        np.testing.assert_allclose(game.hedge(flat,np.ones((8,10))),expected,atol=1.e-9)

    def test_implementation_switches(self):
        a=np.arange(7,dtype=float)
        hedges=100*a[:,None]
        marks=1000*a[:,None]
        for ref in game.ENGINES[:2]:
            values=game.game(ref,a,hedges,marks)
            for i in range(4):
                self.assertNotEqual(values[1<<i,0],values[0,0])
            for exo,dynamic in ((None,False),(2.,True),(2.,False)):
                rows=game.game(ref,a,hedges,marks,exo,dynamic)
                if exo is not None:
                    np.testing.assert_array_equal(rows[::2],rows[1::2])
                if not dynamic:
                    np.testing.assert_array_equal(rows[:4],rows[4:8])
            with_missing=hedges.copy()
            with_missing[-1]=np.nan
            self.assertTrue(np.isnan(game.game(ref,a,with_missing,marks)[15]).all())
            self.assertTrue(np.isfinite(game.game(ref,a,with_missing,marks,dynamic=False)).all())

    def test_pipeline(self):
        import worker21 as w
        import merge21 as m
        from unittest.mock import patch
        from io import BytesIO
        import json
        rng=np.random.default_rng(10)
        spot=np.ones((250,31))*2500+np.arange(31)
        var=np.full_like(spot,.04)
        params={k:[.04,i+1,.05,.2,-.5] for i,k in enumerate(game.ENGINES)}
        def price(engine,x,*args):
            y=game.ENGINES.index(engine)
            return np.column_stack((x[:,0]-2300.+x[:,6]+y,np.full(len(x),.4+.01*y)+x[:,6]*.02)),0
        reference=np.stack([np.full((250,3),210.+2+i) for i in range(3)])
        fake=BytesIO()
        np.savez(fake,premium=np.arange(3)+150.,prices=reference,spot=spot[:,10],var=var[:,10])
        fake.seek(0)
        with patch.object(w,'price',side_effect=price),patch.object(w,'RISK',fake),patch.object(
                w,'coupled_paths',return_value=iter([(30,spot,var)])):
            d=w.job(0,{'params':params},None,None)
        d['meta']=np.array(json.dumps(dict(job=0,gate='demo',seconds=.1)))
        m.verify_block(d,0,'demo')
        with self.assertRaises(ValueError):
            m.verify_block(d,0,'another')
        panel={**d,'initial':d['initial'][None],'events':d['events'][None],
               'flags':d['flags'][None],'id':np.arange(250),'external':np.array([151.,453.])}
        panel['hedge'][0,0,0]=np.nan
        panel['mark'][1,1,2]=np.nan
        result=m.analyze(panel,19)
        self.assertEqual(len(result['effects']),192)
        self.assertEqual(len(result['coalitions']),256)
        groups=result['availability'].groupby(['book','trading']).matched.mean()
        self.assertEqual(groups['ATM','static'],250)
        self.assertEqual(groups['ATM','dynamic'],249)
        self.assertEqual(groups['ladder','dynamic'],249)
        self.assertEqual(groups['ladder','static'],249)
        seed=[471021,1,1]
        values=rng.normal(size=(3,332))
        blocks=np.arange(332)//250
        boot=m.bootstrap(values,blocks,19,seed)
        np.testing.assert_allclose(boot[0],game.es(values))
        group_shift=np.stack([np.ones(332),blocks.astype(float)])
        result=m.bootstrap(group_shift,blocks,19,seed)
        np.testing.assert_allclose(result,1.)

    def test_tails(self):
        rng=np.random.default_rng(211)
        for n in (1,14,40,43,101,309):
            x=rng.integers(0,10,size=(10,n)).astype(float)
            np.testing.assert_allclose(game.es(x),[tail(row,.975)['es'] for row in x],atol=1.e-10)


if __name__=='__main__':
    unittest.main()
