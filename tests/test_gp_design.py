"""Small analytic fixtures for 12; no stored surfaces. OpenAI Codex assisted."""
from unittest import TestCase, main
from unittest.mock import patch
import numpy as np
from spxv2 import gp_design as gp


def fixture(offset,split):
    # Deliberately artificial perturbation with a closed-form derivative.
    rng=np.random.default_rng(930+offset)
    nq=8
    groups=np.repeat(np.arange(offset,offset+nq),4)
    n=len(groups)
    state=rng.uniform([.02,.2,.015,.1,-.88],[.17,7,.12,.8,-.1],(nq,5))
    x=np.column_stack((np.full(n,2500.),rng.uniform(1900,3100,n),rng.uniform(.05,.95,n),
                       rng.uniform(-.01,.06,n),rng.uniform(-.09,.04,n),np.repeat(state,4,axis=0)))
    s,k,t,r,q=x[:,:5].T
    p,d=gp.reference(x,'analytic').T
    feature=np.log(k/s)
    a=.005*x[:,5]
    call=s*(p+a*feature**2)
    delta=d+a*(feature**2-2*feature)
    stock=np.exp(-q*t)
    return dict(X=x,group=groups,pair=np.arange(offset*4,offset*4+n),split=split,
                price=np.column_stack((call,call-stock*s+k*np.exp(-r*t))),
                delta=np.column_stack((delta,delta-stock)),valid=np.ones((n,2),bool))


class GPDesign(TestCase):
    def setUp(self):
        self.a=fixture(0,'train')
        self.b=fixture(8,'validation')

    def test_roles_and_pair_rejections(self):
        gp.partitions(self.a,self.b)
        for phase in ('stress','test','train','validation2'):
            with self.assertRaises(ValueError):
                gp.partitions(self.a,dict(self.b,split=phase))
        with self.assertRaises(ValueError):
            gp.partitions(self.a,dict(self.b,group=self.a['group']))
        with self.assertRaises(ValueError):
            gp.partitions(self.a,dict(self.b,pair=self.a['pair']))
        hidden=self.a['X'].copy()
        hidden[:,5:]=self.b['X'][:,5:]
        with self.assertRaises(ValueError):
            gp.partitions(dict(self.a,X=hidden),self.b)
        broken=self.b['delta'].copy()
        broken[0,1]+=1.
        with self.assertRaises(ValueError):
            gp.partitions(self.a,dict(self.b,delta=broken))
        self.a['valid'][:4,1]=False
        self.a['price'][:4]=np.nan
        gp.partitions(self.a,self.b)
        self.assertTrue(np.min(gp.selected_ids(self.a,7))>=4)
        with self.assertRaises(ValueError):
            gp.selected_ids(self.a,8)
        self.assertEqual(gp.paired_mask(dict(self.a,valid=np.ones(32,dtype=bool))).shape,(32,))

    def test_nested_ids(self):
        first=gp.selected_ids(self.a,4)
        bigger=gp.selected_ids(self.a,8)
        np.testing.assert_array_equal(first,bigger[:4])
        self.assertEqual(len(np.unique(self.a['group'][bigger])),8)
        with self.assertRaises(ValueError):
            gp.compare(self.a,self.b,budgets=(4,8))

    def test_log_derivatives(self):
        x=np.array([[-.9,.72],[-.15,.39],[.9,-.6],[.69,.52]])
        y=np.array([1.,3.,-.5,.3])
        logs=np.array([-.1,-1.1,.25,-.2])
        for kind in gp.KERNELS:
            def f(a):
                return gp.likelihood(a,x,y,kind)[0]
            eye=np.eye(len(logs))*1e-6
            central=np.array([(f(logs+d)-f(logs-d))/(2e-6) for d in eye])
            np.testing.assert_allclose(gp.likelihood(logs,x,y,kind)[1],central,rtol=2e-6,atol=1e-7)

    def test_jitter_and_intervals(self):
        L,ratio,fail=gp.factor(np.array([[1.,1+2e-10],[1+2e-10,1.]]),0.)
        self.assertEqual((ratio,fail),(1e-8,1))
        self.assertEqual(L.shape,(2,2))
        with self.assertRaises(np.linalg.LinAlgError):
            gp.factor(np.array([[1.,2.],[2.,1.]]),0.)
        points=np.array([[0.],[1.]])
        for kind in gp.KERNELS:
            gp1=gp.Exact(points,np.array([1.,3.]),kind,iterations=0)
            _,obs=gp1.predict(points,observation=True)
            _,latent=gp1.predict(points)
            np.testing.assert_allclose(obs**2-latent**2,gp1.unit**2*np.exp(2*gp1.logs[1]),rtol=2e-8)
            _,grad=gp1.predict(np.array([[0.]]),derivative=2.)
            self.assertGreater(grad[0],0)
            with self.assertRaises(ValueError):
                gp1.predict(points,derivative=0)

    def test_fixed_strike_and_parity(self):
        a,b=self.a,self.b
        x=b['X'][:7]
        for mean in gp.MEANS:
            for kind in gp.KERNELS:
                model=gp.PriceGP(a['X'],a['price'][:,0],a['delta'][:,0],mean,kind,iterations=0)
                gaps=model.control(x)
                self.assertLess(np.max(gaps[1e-5]),1e-5)
                call=model.predict(x)
                put=model.predict(x,side='P')
                s,k,t,r,q=x[:,:5].T
                np.testing.assert_allclose(call[:,0]-put[:,0],s*np.exp(-q*t)-k*np.exp(-r*t),atol=1e-10)
                for j in (2,4):
                    np.testing.assert_allclose(call[:,j]-put[:,j],np.exp(-q*t))
                np.testing.assert_allclose(call[:,[1,3,5]],put[:,[1,3,5]])
                high=x.copy()
                high[:,:2]*=2
                np.testing.assert_allclose(model(high)[0],2*model(x)[0])
                np.testing.assert_allclose(model(high)[1],model(x)[1])

    def test_grids(self):
        for t in (1.,.5,.1):
            a,b,region=gp.lecture_grids(t)
            self.assertEqual((len(a),len(b)),(900,1600))
            self.assertTrue(np.all(a[:,2]==t))
            self.assertIn('outside',region)
            self.assertIn('inside',region)
        tiny=a[::113]
        price,delta=gp.reference(tiny,'analytic').T
        grid=gp.PriceGP(tiny,tiny[:,0]*price,delta,'analytic','matern52',grid=True,iterations=0)
        moved=b[:2].copy()
        moved[:,2]=.5
        with self.assertRaises(ValueError):
            grid(moved)
        with self.assertRaises(ValueError):
            gp.lecture_grids(.9)

    def test_derivative_covariance(self):
        # Independent covariance assembled by perturbing the two normalised log coordinates.
        x=np.array([[-.8,.1],[.5,.7],[.2,-.6]])
        z=np.array([[.32,.3]])
        step=np.array([[1e-4,0.]])
        width=.32
        for kind in gp.KERNELS:
            model=gp.Exact(x,np.array([-1.,.8,1.1]),kind,iterations=0)
            def op(a,b):
                c=gp.kernel(a,b,model.logs,kind)
                return c-(gp.kernel(a+step,b,model.logs,kind)-gp.kernel(a-step,b,model.logs,kind))/(2*step[0,0]*width)
            cross=op(z,x)
            prior=op(z,z)-(op(z,z+step)-op(z,z-step))/(2*step[0,0]*width)
            v=np.linalg.solve(model.L,cross.T)
            mu,sd=model.predict(z,derivative=width)
            np.testing.assert_allclose(mu,model.bias+model.unit*cross@model.alpha,rtol=2e-6)
            np.testing.assert_allclose(sd**2,model.unit**2*(prior[0]-np.sum(v*v)),rtol=2e-6)

    def test_fixture_comparison(self):
        # No label file or held-out population is opened by this path.
        with patch('numpy.load',side_effect=AssertionError('No reader')):
            result=gp.compare(self.a,self.b,budgets=(3,5,8),iterations=1,fixture=True)
        self.assertEqual(len(result['fits']),24)
        self.assertTrue(result['fits'].fixture.all())
        self.assertTrue((result['fits'].evaluations>0).all())
        self.assertEqual(set(result['coverage'].level),set(gp.LEVELS))
        self.assertEqual(len(result['validation']),32)
        self.assertEqual(result['groups'].group.nunique(),8)
        self.assertTrue(result['coverage'].coverage.dropna().between(0,1).all())
        self.assertTrue(np.isfinite(result['coverage'].width.dropna()).all())
        priced=result['gp_accuracy'].query("region=='all'")
        self.assertTrue((priced.n==32).all())
        self.assertEqual(len(priced),72)
        self.assertTrue(np.isfinite(priced.log_score).all())
        self.assertEqual(result['model'].mean,'analytic')
        self.assertEqual(result['model'].models[0].kind,'matern52')


if __name__=='__main__':
    main()
