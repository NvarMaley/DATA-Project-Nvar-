"""Invented numerical examples only. OpenAI Codex assisted."""
from unittest import TestCase
from spxv2.bs_validation import *
from spxv2.market_iv import independent,load_quotes
from spxv2.iv_evidence import MONTHS


class IvControls(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine=Engine()

    def test_grid_and_special_cases(self):
        result=verify_analytical(self.engine)
        self.assertGreater(result['regular'],1000)
        self.assertGreater(result['recovered'],100)
        self.assertEqual(result['limiting'],36)

    def test_domains(self):
        for values in [(0,100,1,0,0,.25,'C'),(50,-1,.2,-.05,.1,.4,'P'),
                       (100,101,1,0,0,math.inf,'C'),(100,100,1,0,.02,-.1,'P')]:
            with self.assertRaises(ValueError):
                self.engine.quote(*values)
        with self.assertRaises(ValueError):
            self.engine.evaluate([[100,100]])

    def test_invalid_numeric_sigma_is_not_an_inverse_request(self):
        self.assertEqual(self.engine.evaluate([[100,100,100,1,1,1,8.,math.inf]])[0,0],1)

    def test_delta_holds_carry_not_forward(self):
        s,t,r,q=3600,87/365,-.015,.043
        for side in ('C','P'):
            v=self.engine.quote(s,3300,t,r,q,.32,side)
            num=(oracle(s+.001,3300,t,r,q,.32,side)-oracle(s-.001,3300,t,r,q,.32,side))/.002
            self.assertAlmostEqual(num,v[1],places=8)

    def test_missing_carry_and_explicit_reprice_error(self):
        x=np.array([[100,100,100,1,1,1,7.9655674554058,np.nan],
                    [100,np.nan,100,1,1,-1,17.,np.nan]])
        y=self.engine.evaluate(x)
        self.assertEqual(OUTCOMES[int(y[1,0])],'no_carry')
        self.assertTrue(math.isnan(y[1,1]))
        independent(x,y)
        y[0,1]+=.001
        with self.assertRaises(ValueError):
            independent(x,y)

    def test_no_held_out_paths(self):
        self.assertEqual(len(MONTHS),156)
        for key in ('202301','202212/../202301','201013','2023-01'):
            with self.assertRaises(PermissionError):
                load_quotes(None,key)

    def test_strict_endpoint_and_no_clipping(self):
        for side,sign in [('C',1),('P',-1)]:
            lo=max(sign*(90-110),0)
            hi=90 if side=='C' else 110
            values=[lo-1e-9,lo,hi,hi+1e-9]
            computed=self.engine.evaluate([[100,90,110,1,1,sign,m,np.nan] for m in values])
            self.assertEqual([OUTCOMES[int(r[0])] for r in computed],['below','boundary','boundary','above'])
            self.assertTrue(np.isnan(computed[:,1]).all())

    def test_release_stops_on_unsolved_numerical_errors(self):
        from spxv2.iv_evidence import validate_release
        for code in ('reprice_failed','no_convergence','unexpected','invalid'):
            with self.assertRaises(ValueError):
                validate_release([0]*9,[['fit',code,1,None]],[0,0,0,0])

    def test_zero_volatility_with_distinct_carry(self):
        r,q,t=0.07,0.021,1.5
        f=100*math.exp((r-q)*t)
        for sign,label in ((1,'C'),(-1,'P')):
            for k in (100,f,115):
                value,delta,_=self.engine.quote(100,k,t,r,q,0,label)
                self.assertAlmostEqual(value,math.exp(-r*t)*max(sign*(f-k),0),places=11)
                self.assertAlmostEqual(delta,sign*math.exp(-q*t)*(.5 if f==k else int(sign*(f-k)>0)),places=12)

    def test_real_sample(self):
        from spxv2.iv_replay import read,invert_slice
        report,days,months,states,shape=read()
        sample=invert_slice()
        self.assertEqual(sample.scipy_iv.count(),1126)
        self.assertEqual((sample.status=='below').sum(),23)
        self.assertEqual(days.solved.sum(),15484559)
        self.assertEqual(len(months),156)
