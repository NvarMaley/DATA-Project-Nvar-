"""Extrapolation denominators, separation and marginal support. OpenAI Codex assisted."""
from unittest import TestCase
import numpy as np
import pandas as pd
from spxv2.synthetic_support import assess_population, LIMITS, KEYS


class SupportTests(TestCase):
    def setUp(self):
        self.quotes = pd.DataFrame(dict(d=['2021-01-04']*4+['2022-01-04'],
            line=range(5), side=['C','P','P','C','C'], role='score', compatible=[True]*3+[False,True],
            spot=2500.,k=[1750.,3250.,3400.,2700.,2500.],days=[7,365,5,30,30],
            rate=-.01,carry=.15))
        self.state = pd.DataFrame([LIMITS[4:,0]],columns=KEYS[5:],index=['2021-01-04'])

    def test_joint_and_marginal(self):
        table=assess_population(self.quotes,self.state,'score','scalar')
        self.assertEqual(len(table),18)
        y=table.loc[table.year==2021].set_index('coordinate')
        self.assertEqual(y.loc['T','below'],1)
        self.assertEqual(y.loc['strike_to_spot','above'],1)
        self.assertEqual(y.loc['T','inside'],2)
        self.assertEqual(y.loc['T','extrapolated'],1)
        self.assertEqual(y.loc['T','incomplete'],1)
        self.assertTrue((table.sides==table.assessed+table.incomplete).all())
        self.assertTrue((table.assessed==table.inside+table.extrapolated).all())
        self.assertEqual(table.loc[table.year==2022,'assessed'].sum(),0)
        self.assertEqual(table.loc[table.year==2022,'missing'].sum(),5)

    def test_boundaries(self):
        with self.assertRaises(ValueError):
            assess_population(self.quotes,self.state,'fit','scalar')
        with self.assertRaises(ValueError):
            assess_population(self.quotes,self.state.iloc[:,::-1],'score','scalar')
        self.quotes.loc[0,'d']='2023-01-03'
        with self.assertRaises(PermissionError):
            assess_population(self.quotes,self.state,'score','scalar')
