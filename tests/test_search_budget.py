"""Matched expenses for synthetic search exercises. OpenAI Codex assisted."""
import unittest
import numpy as np
from spxv2.search_budget import allocate, evaluate_locked, improvement, METHODS


class Audit(unittest.TestCase):
    def test_degenerate(self):
        np.testing.assert_array_equal(improvement(1.,[0.,2.],[0.,0.]),[1.,0.])
        with self.assertRaises(ValueError):
            improvement(2.,0.,-1.)

    def test_failed_calls_and_frozen_scores(self):
        calls=[]
        def fit(x):
            calls.append(x.copy())
            if len(calls)%100==4:
                raise ArithmeticError('fixture')
            return x-np.array([.04,1.4,.06,.3,-.4])
        rows=allocate(fit,iterations=0)
        self.assertEqual(len(calls),400)
        for i in range(4):
            np.testing.assert_array_equal(calls[100*i:100*i+10],calls[:10])
            self.assertEqual(rows[100*i+3]['status'],'failed')
        self.assertEqual(sum(r['origin']=='uniform' for r in rows),18)
        seen=[]
        scores=evaluate_locked(rows,lambda x:seen.append(x) or float(x@x))
        self.assertEqual(sum(r['score_calls'] for r in scores),len(seen))
        self.assertEqual(len(scores),24)
        self.assertEqual([r['requests'] for r in scores if r['mode']=='calls'],[25]*4+[50]*4+[100]*4)
        with self.assertRaises(ValueError):
            evaluate_locked(rows[:-1],lambda x:self.fail())
