"""Checks on invented data only. OpenAI Codex assisted."""
from unittest import TestCase
from spxv2.decision_register import PAIRS, joint_accuracy, decisions, register


class Register(TestCase):
    def setUp(self):
        self.rows=[dict(evidence='invented',family='H4',candidate=a,reference=b,difference=x,p_raw=p)
                   for (a,b),x,p in zip(PAIRS,(1.,-.2,.0),(.015,.03,.9))]

    def test_families(self):
        self.assertEqual([r[0] for r in register()],['H1','H2','H3','H4','H5'])
        result=decisions('H4',self.rows[::-1])
        self.assertEqual([v['conclusion'] for v in result],['higher','undetermined','undetermined'])
        self.assertAlmostEqual(result[0]['adjusted_p'],.045)
        self.assertAlmostEqual(result[1]['adjusted_p'],.06)

    def test_reject_mixed_records(self):
        for rows in (self.rows[:2],self.rows+self.rows[:1],[dict(self.rows[0],family='H3'),*self.rows[1:]],
                     [dict(self.rows[0],p_raw=float('nan')),*self.rows[1:]]):
            with self.assertRaises(ValueError):
                decisions('H4',rows)

    def test_joint_limits(self):
        self.assertTrue(joint_accuracy(.999,.009))
        self.assertFalse(joint_accuracy(1.,.009))
        self.assertFalse(joint_accuracy(.999,.01))
        with self.assertRaises(ValueError):
            joint_accuracy(float('nan'),.01)

    def test_exposure_and_order(self):
        for fields in (dict(evidence='market'),dict(evidence='validation'),dict(p_raw=-.01),
                       dict(p_raw=1.01),dict(candidate=PAIRS[0][1],reference=PAIRS[0][0])):
            with self.assertRaises(ValueError):
                decisions('H4',[dict(self.rows[0],**fields),*self.rows[1:]])
        rows=[dict(row,p_raw=.05) for row in self.rows]
        self.assertEqual([round(r['adjusted_p'],3) for r in decisions('H4',rows)],[.15]*3)
