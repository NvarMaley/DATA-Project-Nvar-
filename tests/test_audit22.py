"""Evidence audit regression checks. Codex assisted."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit22 import development,release_checks,adverse,restrictions,interactions
from regime20 import load


class TestAudit(unittest.TestCase):
    def test_separation_and_failures(self):
        parts=development()
        self.assertEqual(release_checks(parts),dict(train=2800,validation=600,test=600,stress=1024))
        self.assertEqual(len(adverse(parts,load()[0])),11)

    def test_economic_controls(self):
        table=restrictions()
        self.assertEqual(len(table),9)
        self.assertEqual(table.query("Split=='test' and Engine=='mlp'").iloc[0]['Price'],724)

    def test_nonadditivity(self):
        gap,table=interactions()
        self.assertLess(gap,1e-9)
        self.assertEqual(len(table),30)
        self.assertTrue((table['Mean absolute']>=0).all())
