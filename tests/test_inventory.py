"""OpenAI Codex assisted with weekly gap and reserved-date counterexamples."""
import unittest
import json
from datetime import date
from spxv2.calendar import reconcile,compact,contract
from spxv2.stage import ROOT

class CalendarChecks(unittest.TestCase):
    def setUp(self):
        self.days=[date(2015,1,d) for d in (5,6,7)]
        self.used=[self.days[0],self.days[0],self.days[2],date(2015,1,10)]
        self.periods=json.loads((ROOT/'config/scope.json').read_text())['periods']

    def test_not_the_number_of_inventory_dates(self):
        rows=reconcile(self.days,self.used,self.periods)
        a=compact(rows,'year',[2015,2016])
        self.assertEqual(a['2015'],dict(scheduled=3,observed=2,missing=1,off_calendar=1,repeats=1))
        self.assertEqual(sum(a['2016'].values()),0)

    def test_overlapping_dates(self):
        for days in [[],self.days+self.days[:1]]:
            with self.assertRaises(ValueError):
                reconcile(days,self.used,self.periods)

    def test_embargo_fence(self):
        for d in [date(2009,12,31),date(2024,1,1)]:
            with self.assertRaises(ValueError):
                reconcile(self.days,self.used+[d],self.periods)

    def test_cross_year_absence(self):
        rows=reconcile([date(2019,12,31),date(2020,1,2)],[date(2020,1,2)],self.periods)
        self.assertEqual([r['period'] for r in rows],['development','validation'])
        self.assertEqual(rows[0]['status'],'missing')

    def test_fixed_totals_wrong_periods(self):
        report={'periods': {},'inventory_matches_notice':True,'missing_january_third_2023':True}
        for name,obs in zip(self.periods,[2498,740,249]):
            report['periods'][name]=dict(scheduled=obs,observed=obs,missing=0,off_calendar=0)
        with self.assertRaises(ValueError):
            contract(report)


if __name__=='__main__':
    unittest.main()
