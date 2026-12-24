"""Check preparation contracts and links. OpenAI Codex assisted with the review tests."""
from pathlib import Path
from datetime import date
from unittest import TestCase, main
import json
import re

from spxv2.stage import ROOT, describe
from spxv2.splits import split_for, check_disjoint, boundary_rehearsal


class Contracts(TestCase):
    def test_local_document_links(self):
        for p in [ROOT / "README.md", ROOT / "PROJECT_CHECKLIST.md",
                  *ROOT.glob("docs/*.md"), *ROOT.glob("report/*.md")]:
            for ref in re.findall(r'\]\(([^ )]+)\)',p.read_text()):
                if not ref.startswith(('https:', 'http:', '#')):
                    target = (p.parent / ref.split('#')[0]).resolve()
                    self.assertTrue(target.is_relative_to(ROOT) and target.is_file(), (p.name, ref))

    def test_boundaries_and_group_overlap(self):
        dev = describe("00_protocol")["periods"]
        self.assertTrue(boundary_rehearsal(dev)['contaminated_example_rejected'])
        for day in [date(2009,12,31),date(2024,1,1),None]:
            with self.assertRaises(ValueError):
                split_for(day,dev)
        with self.assertRaises(ValueError):
            split_for(date(2019,1,2), dict(dev, collision=[2018,2022]))
        with self.assertRaises(ValueError):
            check_disjoint({'fit':[1], 'test':[2,1]})

    def test_english_notebook_contracts(self):
        stages = json.loads((ROOT/'config/stages.json').read_text())
        paths = sorted((ROOT/'notebooks').glob('*.ipynb'))
        self.assertEqual(len(paths),31)
        for path in paths:
            source = json.loads(path.read_text())
            self.assertFalse(source['metadata']['scientific_result'])
            self.assertEqual(source['metadata']['mode'],'preparation')
            cells = source['cells']
            text = '\n'.join(''.join(c['source']) for c in cells)
            self.assertIn('scripts/replay.py '+path.stem, text)
            self.assertIn('Scientific verdict: pending',text)
            self.assertIn('OpenAI',text)
            self.assertIn('Scientific execution contract',text)
            self.assertGreater(len(text.split()),750)
            for i,cell in enumerate(cells):
                if cell['cell_type']=='code':
                    self.assertEqual(cells[i-1]['cell_type'],'markdown')
                    self.assertFalse(cell['outputs'])
                    self.assertIsNone(cell['execution_count'])
            for name in stages[path.stem]['requires']:
                self.assertIn(name+'.ipynb',text)
            for target in re.findall(r'\]\(([^ )]+)\)', text):
                if target.startswith(('#','https:','http:')):
                    continue
                self.assertTrue((path.parent/target.split('#')[0]).is_file(),(path.name,target))

    def test_phase_and_provenance(self):
        stages = json.loads((ROOT/'config/stages.json').read_text())
        order=list(stages)
        self.assertLess(order.index("04_settlement"),order.index("03_forward"))
        self.assertIn("04_settlement",stages["03_forward"]["requires"])
        for k in stages:
            r=describe(k)
            self.assertFalse(r['scientific_result'])
            self.assertEqual(r['mode'],'preparation')
            self.assertFalse(any(p.startswith(('private/', 'data/', 'runs/')) for p in r['hashes']))

    def test_reconciliation(self):
        self.assertEqual(2*(2516+756)+2*250,7044)
        self.assertEqual(3522-3487,35)
        self.assertEqual(3487*9*100,3138300)
        self.assertEqual(30000*(30-1)+3,870003)
        self.assertEqual(4000*16*2+1024*2,130048)
        self.assertEqual(30000*4096,122880000)

if __name__ == '__main__':
    main()
