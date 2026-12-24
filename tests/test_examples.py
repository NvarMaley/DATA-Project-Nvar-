"""OpenAI Codex drafted independent examples for ranks, denominators and phase safety."""
import unittest
from spxv2.evidence import tail, paired_mae, rehearsal, verify_partition

class Evidence(unittest.TestCase):
    def test_fractional_mass_and_var(self):
        self.assertAlmostEqual(tail([10,6,2,0],0.625)['es'],13/1.5)
        self.assertEqual(tail([10,6,2,0],0.625)['var'],6)

    def test_exact_ranks(self):
        for confidence,mass in [(0.95,1500),(0.975,750),(0.99,300)]:
            out=tail([8]*30000,confidence)
            self.assertEqual(out,dict(var=8,es=8,tail_mass=mass))

    def test_paired_weighting(self):
        rows=[(1,'A',0,4),(2,'A',0,1),(2,'B',0,1),(2,'C',0,1)]
        self.assertEqual(paired_mae(rows),dict(session_equal=2.5,quote_equal=1.75,sessions=2,matched=4))
        with self.assertRaises(ValueError):
            paired_mae(rows+rows)

    def test_all_failures_are_visible(self):
        self.assertEqual(verify_partition([1,2],[(1,'failed'),(2,'missing')]),dict(failed=1,missing=1))
        self.assertEqual(rehearsal()['injections_rejected'],8)

if __name__=='__main__':
    unittest.main()
