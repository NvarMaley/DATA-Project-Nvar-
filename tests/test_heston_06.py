"""Deterministic adapter and quarantine regressions. OpenAI Codex assisted."""
import unittest
import math
from unittest.mock import patch
from dataclasses import replace
from pathlib import Path
import numpy as np
from spxv2.heston_cases import lock,BASE
from spxv2.heston_scalar import (ScalarCompiler,adaptive,raw_cf,ode_transform,affine,
        mean_variance,scalar_python,deterministic)
from spxv2.heston_batch import fixed,guarded,kernels
from spxv2.heston_audit import expected_shortfall,hedge_loss


class HestonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases,cls.paths,cls.seal=lock()
        cls.driver=ScalarCompiler()

    def test_known_paper_parameters(self):
        # Numerical benchmark obtained from the usual one-year Heston tuple.
        opt=replace(self.cases[0],spot=100,strike=100,t=1.,r=.05,q=0,v0=.04,kappa=2.,
                    theta=.04,xi=.3,rho=-.7)
        a=adaptive(opt)
        self.assertAlmostEqual(a['price'],10.39421856515,places=7)
        b=adaptive(opt,self.driver)
        self.assertLess(abs(a['delta']-b['delta']),1e-9)

    def test_shifted_measure_and_moment(self):
        for i in (0,14,15,16,17):
            o=self.cases[i*16]
            self.assertAlmostEqual(abs(raw_cf(o,0)-1),0,places=12)
            self.assertAlmostEqual(abs(raw_cf(o,-1j)/o.spot-math.exp((o.r-o.q)*o.t)),0,places=12)
            self.assertLess(abs(ode_transform(o,3-1j)-np.exp(affine(o,3,1)[0])),1e-10)
            for j in (0,1):
                _,memory=self.driver.callback(o,j)
                self.assertAlmostEqual(self.driver.integrand(0.,memory),scalar_python(o,j)(0.),places=10)

    def test_near_shift_limit(self):
        o=replace(self.cases[0],xi=.5,rho=.2,kappa=.10000000000001,t=1)
        _,memory=self.driver.callback(o,1)
        self.assertAlmostEqual(self.driver.integrand(0.,memory),scalar_python(o,1)(0.),places=11)

    def test_mixed_expiries(self):
        c=self.cases
        request=[c[4],c[31],c[24],c[17],c[0],c[16],c[270],c[374]]
        z=fixed(request,256,400)
        self.assertEqual([v['price'] for v in z],[v['price'] for v in fixed(reversed(request),256,400)][::-1])
        self.assertEqual([v['delta'] for v in z],[fixed([o],256,400)[0]['delta'] for o in request])
        with self.assertRaises(ValueError):
            fixed([c[4],c[4]])

    def test_alignment_and_fifo(self):
        rows=self.cases[:4]
        low=fixed(rows,256,400)
        top=fixed(rows,512,800)
        with self.assertRaises(ValueError):
            guarded(rows,self.driver,top[::-1],low)
        with self.assertRaises(ValueError):
            guarded([replace(o,q=o.q+.01) for o in rows],self.driver,top,low)
        self.assertEqual(len(guarded(iter(rows),self.driver)[0]),4)

    def test_invalid_before_caching(self):
        o=self.cases[0]
        for x in [replace(o,spot=0),replace(o,strike=-3),replace(o,t=-.1),replace(o,rho=-2),
                  replace(o,xi=-.1),replace(o,q=np.nan),replace(o,side='?')]:
            with self.assertRaises(ValueError):
                fixed([x])

    def test_recovery_quarantine(self):
        row=[self.cases[0]]
        low=fixed(row,256,400)
        high=fixed(row,512,800)
        high[0]['valid']=False
        with patch('spxv2.heston_batch.adaptive',side_effect=ArithmeticError('Synthetic failure')):
            output,events,_=guarded(row,self.driver,high,low)
        self.assertFalse(output[0]['valid'])
        self.assertEqual(output[0]['branch'],'quarantine')
        self.assertEqual(len(events),1)

    def test_es_tail_mass(self):
        self.assertAlmostEqual(expected_shortfall([4.,3.,1.,0.,-1.],.7),11/3)
        with self.assertRaises(ValueError):
            expected_shortfall([0.,np.nan],.99)
        with self.assertRaises(ValueError):
            expected_shortfall([], .95)

    def test_settled_limits_and_holdout_shape(self):
        rows=self.cases
        self.assertEqual(len(rows),838)
        self.assertEqual(len(self.paths),205)
        instant=replace(rows[0],t=0,strike=rows[0].spot)
        self.assertEqual(deterministic(instant),(0.,.5))
        self.assertEqual(deterministic(replace(instant,side='P')),(0.,-.5))
        self.assertEqual(len({x.name for x in self.paths}),205)
