"""Test the selection rule on invented dates only. OpenAI Codex assisted."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import select17b as s


class Selection(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual([s.group(x) for x in (19.99,20,29.99,30,float('nan'))],[0,1,1,2,-1])

    def test_roster(self):
        pool={str(i):dict(group=i%3) for i in range(100,200)}
        first=s.sample(pool)
        self.assertEqual(first,s.sample(dict(reversed(list(pool.items())))))
        self.assertEqual(len(set(x['date'] for x in first)),30)
        self.assertEqual(sorted(x for r in first for x in r['seeds']),list(range(571100,571190)))
        self.assertEqual(sum(x['size'] for x in first),100)
        for g in range(3):
            self.assertEqual([r['stratum'] for r in first if r['group']==g],list(range(10)))
        with self.assertRaises(ValueError):
            s.sample({k:v for k,v in pool.items() if v['group']!=2})


if __name__=='__main__':
    unittest.main()
