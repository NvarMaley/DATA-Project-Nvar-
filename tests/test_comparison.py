"""OpenAI Codex drafted these population and inference regression checks."""
import unittest
from spxv2.comparison import chunks, paired_cost, paired_es, loss_grid, holm

METHODS=['heston_scalar','heston_optimized','mlp']


class Comparison(unittest.TestCase):
    def setUp(self):
        self.keys=[(7,0),(7,1),(9,0),(9,1)]
        self.data=[(*k,m,x) for k,losses in zip(self.keys,[(0,0,4),(6,6,1),(10,10,8),(2,2,2)])
                   for m,x in zip(METHODS,losses)]

    def test_tail_sign_and_order(self):
        def compare(rows):
            return paired_es(rows,self.keys,METHODS,0.75,100,100)
        first=compare(self.data)
        self.assertEqual(first,compare(self.data[::-1]))
        self.assertEqual([r['difference_usd'] for r in first],[-2,-2,0])
        self.assertEqual(first[-1]['ci95_usd'],[0,0])

    def test_no_missing_or_extra(self):
        for invalid in [self.data[:-1],self.data+self.data[:1],
                        self.data+[(1,1,'other',10)],self.data[:-1]+[(9,1,'mlp',float('nan'))]]:
            with self.assertRaises(ValueError):
                loss_grid(invalid,self.keys,METHODS)

    def test_holm_order(self):
        self.assertEqual(holm([0.05,0.01,0.04]),[0.08,0.03,0.08])
        for p in [[],[-0.1],[float('nan')]]:
            with self.assertRaises(ValueError):
                holm(p)

    def test_paired_timing(self):
        records=[(i,m,v) for i in range(3) for m,v in zip(METHODS,[30,10,2])]
        self.assertEqual(paired_cost(records,METHODS)['heston_optimized_over_mlp'],5)
        with self.assertRaises(ValueError):
            paired_cost(records[1:],METHODS)

    def test_full_residual(self):
        spans=list(chunks(30000,256))
        self.assertEqual(sum(stop-start for start,stop in spans),30000)
        self.assertEqual(spans[-1],(29952,30000))
        self.assertTrue(all(a[1]==b[0] for a,b in zip(spans,spans[1:])))


if __name__=='__main__':
    unittest.main()
