"""Invented contracts and fixed weights only. OpenAI Codex assisted."""
from dataclasses import replace
from unittest import TestCase, main

import numpy as np

from spxv2.mlp_design import (
    FEATURES, BUMPS, SEEDS, Scaler, anchor, features, fit_scaler, normalised_target,
    linear_benchmark, network, gradient_checks, nested_groups, check_development,
    paired_rows, candidate_grid, residual_grid, complete_grid, select_trial,
)


def fixture(offset, split):
    rng = np.random.default_rng(42+offset)
    groups = np.arange(offset, offset+4)
    state = rng.uniform([.02,.3,.01,.1,-.9], [.1,4.,.1,.7,-.2], (4,5))
    x = np.column_stack((np.full(64,2500.),rng.uniform(1900,3100,64),rng.uniform(8/365,1,64),
                         rng.uniform(-.005,.06,64),rng.uniform(-.05,.03,64),np.repeat(state,16,axis=0)))
    return dict(X=np.repeat(x,2,axis=0), side=np.tile(['C','P'],64), group=np.repeat(groups,32),
                pair=np.repeat(np.arange(16*offset,16*(offset+4)),2), split=split)


class MLPDesign(TestCase):
    def setUp(self):
        self.a = fixture(0,'train')
        self.b = fixture(4,'validation')
        self.x,self.cp = self.a['X'], self.a['side']
        self.scaler = fit_scaler(self.x,self.cp)

    def test_coordinates_and_floors(self):
        f = features(self.x,self.cp)
        self.assertEqual(len(FEATURES),10)
        np.testing.assert_allclose(f[:,0],np.log(self.x[:,1]/self.x[:,0]))
        np.testing.assert_equal(f[:,1:9],self.x[:,2:])
        np.testing.assert_equal(f[:2,9],[1.,-1.])
        z = self.scaler.transform(self.x,self.cp)
        np.testing.assert_allclose(z.mean(axis=0),0,atol=1e-12)
        np.testing.assert_allclose(z.std(axis=0),1,atol=1e-12)
        constant = self.x.copy()
        constant[:,3] = .03
        with self.assertRaises(ValueError):
            fit_scaler(constant,self.cp)
        with self.assertRaises(ValueError):
            fit_scaler(self.x,self.cp,split='validation')
        with self.assertRaises(ValueError):
            fit_scaler(self.x,'C')
        with self.assertRaises(ValueError):
            features(self.x,'unknown')
        with self.assertRaises(ValueError):
            Scaler(np.ones(10),np.zeros(10))
        with self.assertRaises(ValueError):
            self.scaler.scale[0] = 1.

    def test_paired_view(self):
        group,pair = self.a['group'][::2], self.a['pair'][::2]
        rows = paired_rows(self.x[::2],group,pair,'train')
        for k in self.a:
            np.testing.assert_array_equal(self.a[k],rows[k])
        with self.assertRaises(ValueError):
            paired_rows(self.x[::2],group[:-1],pair,'train')
        with self.assertRaises(ValueError):
            paired_rows(self.x[::2],group,pair,'unknown')

    def test_grouping_leaks(self):
        self.assertEqual(check_development(self.a,self.b),
                         dict(group=8,pair=128,surface=8,contract=128))
        for field in ('group','pair','X','side','split'):
            modified = dict(self.b)
            if field=='X':
                modified['X'] = self.a['X'].copy()
                modified['X'][:,3] += .01  # Same Heston state with different rates, different IDs.
            elif field=='side':
                modified['side'] = 'P'
            elif field=='split':
                modified[field] = 'train'
            else:
                modified[field] = self.a[field]
            with self.assertRaises(ValueError, msg=field):
                check_development(self.a,modified)
        broken = self.b['X'].copy()
        broken[4,1] *= 1.01
        with self.assertRaises(ValueError):
            check_development(self.a,dict(self.b,X=broken))
        before = self.scaler.center.copy()
        self.b['X'][:,1] *= 2
        np.testing.assert_array_equal(fit_scaler(self.x,self.cp).center,before)

    def test_analytic_parity(self):
        x = self.x
        calls,dc = anchor(x,'C')
        puts,dp = anchor(x,'P')
        stock = np.exp(-x[:,4]*x[:,2])
        np.testing.assert_allclose(dc-dp,stock,atol=1e-13)
        np.testing.assert_allclose(calls-puts,x[:,0]*stock-x[:,1]*np.exp(-x[:,3]*x[:,2]),atol=1e-10)
        y = anchor(x,self.cp)[0]
        np.testing.assert_equal(normalised_target(x,self.cp,y,residual=True),np.zeros(len(x)))
        np.testing.assert_allclose(normalised_target(x,self.cp,y),y/x[:,0])

    def test_linear_coefficients(self):
        f = features(self.x,self.cp)
        points = self.x[:,0]*(.5+.06*f[:,0]-.1*f[:,3])
        linear = linear_benchmark(self.x,self.cp,points)
        price,delta = linear(self.x,self.cp)
        np.testing.assert_allclose(price,points,atol=1e-8)
        np.testing.assert_allclose(delta,points/self.x[:,0]-.06,atol=1e-10)
        self.assertTrue(all(r['breaches']==0 for r in gradient_checks(linear,self.x,self.cp)))

    def test_forward_delta_fixed_strike(self):
        rng = np.random.default_rng(9)
        layers = [(rng.normal(scale=.04,size=(a,b)),rng.normal(scale=.02,size=b))
                  for a,b in ((10,8),(8,8),(8,1))]
        x = self.x.copy()
        x[:4,1] = x[:4,0]*[.7,1.3,.7,1.3]
        scaled = x.copy()
        scaled[:,:2] *= 2.65
        for activation in ('softplus','silu'):
            for residual in (False,True):
                def predict(arr,side):
                    return network(arr,side,self.scaler,layers,activation,residual)
                price,delta = predict(x,self.cp)
                p,d = predict(scaled,self.cp)
                np.testing.assert_allclose(p,price*2.65,atol=1e-10)
                np.testing.assert_allclose(d,delta,atol=1e-12)
                reports = gradient_checks(predict,x,self.cp)
                self.assertEqual(len(reports),2*len(BUMPS))
                self.assertTrue(all(r['count']>=4 for r in reports))
                self.assertTrue(all(r['breaches']==0 for r in reports),reports)
        zero = [(np.zeros((10,1)),np.zeros(1))]
        z = network(x,self.cp,self.scaler,zero,residual=True)
        np.testing.assert_array_equal(z,anchor(x,self.cp))
        self.assertTrue(any(r['breaches'] for r in gradient_checks(
            lambda u,a:(anchor(u,a)[0],np.zeros(len(u))),x,self.cp)))

    def test_prespecified_grid(self):
        grid = complete_grid(7,15)
        self.assertEqual([p.id for p in grid], list(range(1,20)))
        self.assertEqual(len(candidate_grid()),8)
        self.assertEqual(len(residual_grid()),2)
        self.assertEqual(len({(p.width,p.depth,p.rate) for p in candidate_grid()}),8)
        self.assertEqual(grid[8],replace(grid[6],id=9,use='activation_check',activation='silu'))
        self.assertEqual(grid[0].parameters,9089)
        self.assertEqual(grid[13].parameters,51073)
        self.assertEqual((grid[0].batch_size,grid[0].max_epochs,grid[0].patience),(512,100,12))
        for family in ('direct','residual'):
            repeats = [t.seed for t in grid if t.kind==family and t.use=='repeat']
            self.assertEqual(repeats,list(SEEDS[1:]))
            self.assertEqual([t.fraction for t in grid if t.kind==family and t.use=='learning_curve'],[.25,.5])
        groups = self.a['group']
        a,b = nested_groups(groups),nested_groups(groups[::-1])
        for f in a:
            np.testing.assert_array_equal(a[f],b[f])
            self.assertEqual(np.isin(groups,a[f]).sum(),int(f*len(groups)))
        self.assertTrue(set(a[.25])<set(a[.5])<set(a[1.]))
        with self.assertRaises(ValueError):
            nested_groups([1,2,3,4,5])

    def test_mae_screen_no_seed_shopping(self):
        rows = [dict(trial=r,id=r.id,status='ok',split='validation',price_mae=10.+r.id)
                for r in complete_grid(3,15)]
        for i in (3,4,15):
            rows[i-1].update(price_mae=.6)
        for r in rows:
            if r['trial'].use!='screen':
                r['price_mae']=0.
        self.assertEqual(select_trial(rows)['id'],3)
        self.assertEqual(select_trial(rows,'residual')['id'],15)
        self.assertEqual(select_trial(rows[:8],'direct')['id'],3)
        rows[2]['status']='failed'
        self.assertEqual(select_trial(rows)['id'],4)
        for invalid in (rows[1:],rows+[rows[0]],[dict(rows[0],split='train'),*rows[1:]],
                        [dict(rows[0],trial=rows[9]['trial']),*rows[1:]]):
            with self.assertRaises(ValueError):
                select_trial(invalid)


if __name__=='__main__':
    main()
