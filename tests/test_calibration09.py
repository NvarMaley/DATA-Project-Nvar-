import unittest
from unittest.mock import patch
import numpy as np
from spxv2 import calibration as cal
from spxv2.calibration_report import objective_check


class CalibrationTests(unittest.TestCase):
    def test_physical_budget(self):
        objective_check()
        def surface(_,params,*args):
            return np.array([params[0]]),0
        with patch.object(cal,'prices',surface),patch.dict(cal.C,{'max_calls_per_start':5}):
            ans=cal.restart([],np.array([1.]),np.ones(1),'scalar',None,cal.BOX,0)
        self.assertEqual(ans['exit'],'budget')
        self.assertEqual(ans['actual'],5)
        self.assertEqual(ans['events'][1]['status'],'cache')
        self.assertEqual(ans['events'][-1]['status'],'budget_stop')
        self.assertIsNone(ans['spectrum'])

    def test_failed_call_charged(self):
        with patch.object(cal,'prices',side_effect=ArithmeticError('failed')):
            ans=cal.restart([],np.ones(1),np.ones(1),'guarded',None,cal.BOX,0)
        self.assertEqual((ans['exit'],ans['actual'],ans['params']),('numerical',1,None))

    def test_full_rank(self):
        def surface(_,params,*args):
            return params,0
        with patch.object(cal,'prices',surface):
            ans=cal.restart([],cal.STARTS[0],np.ones(5),'scalar',None,cal.BOX,0)
        self.assertEqual(ans['actual'],6)
        self.assertEqual(ans['exit'],'converged')
        np.testing.assert_allclose(ans['spectrum'],sorted(np.diff(cal.BOX).ravel(),reverse=True))
