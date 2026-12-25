"""OpenAI Codex assisted. Synthetic queue checks without solver access or market inputs."""
from unittest import TestCase,main
from types import SimpleNamespace
import fill09 as f


def jobs(day,second,fit_count=100):
    return [(engine,SimpleNamespace(d=d,retained_fit=fit_count,fit_ready=True))
            for d in (day,second) for engine in ('guarded','scalar')]


class FillCalendar(TestCase):
    def test_allocation(self):
        inventory=f.inventory()
        self.assertEqual(len(inventory),len(set(inventory)))
        self.assertEqual(sum(n for n,_ in f.PLAN.values()),40)
        self.assertFalse(any(s>='202301' for s in inventory))

    def test_restart_gates(self):
        dates={'202205':jobs('2022-05-31','2022-05-30'),
               '202203':jobs('2022-03-31','2022-03-30')}
        self.assertEqual(len(f.next_jobs(dates,set())),4)
        done={('guarded','2022-03-31'),('scalar','2022-03-31'),('guarded','2022-05-31')}
        queue=f.next_jobs(dates,done)
        self.assertEqual([(e,row.d) for _,e,row,_ in queue],
            [('scalar','2022-05-31'),('scalar','2022-03-30'),('guarded','2022-03-30')])
        self.assertTrue(queue[0][-1])
        self.assertFalse(queue[1][-1])

    def test_probes_block_both_engines(self):
        assignments={'202205':jobs('2022-05-31','2022-05-30')}
        for e in ['guarded','scalar']:
            tasks=f.next_jobs(assignments,{(e,'2022-05-31')})
            self.assertEqual(len(tasks),1)
            self.assertNotEqual(tasks[0][1],e)
            self.assertTrue(tasks[0][-1])

    def test_disjoint_return(self):
        table={'202205':jobs('2022-05-31','2022-05-30',1000),
               '202203':jobs('2022-03-31','2022-03-30',1400)}
        seen=set()
        while arrivals:=f.next_jobs(table,seen):
            for m,e,row,pilot in arrivals:
                self.assertNotIn((e,row.d),seen)
                self.assertEqual(m,row.d.replace('-','')[:6])
                seen.add((e,row.d))
        self.assertEqual(len(seen),8)


if __name__=='__main__':
    main()
