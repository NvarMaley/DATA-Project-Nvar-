"""Layout and missing-dependency checks, without running any attribution jobs."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import rebuild_workspace as bridge


def assembled():
    path=bridge.ROOT/'notebooks/21_modules.ipynb'
    cells=json.loads(path.read_text())['cells']
    return [('c' if c['cell_type']=='code' else 'm',''.join(c['source'])) for c in cells]


class TestRebuild(unittest.TestCase):
    def test_no_partial_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            with self.assertRaises(FileNotFoundError):
                bridge.prepare(p)
            (p/'complete.json').write_text(json.dumps({'stage':13,'tasks':{}}))
            with self.assertRaises(ValueError):
                bridge.prepare(p)

    def test_copy_and_corruption(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            home=Path(d)
            source=home/'search'
            jobs=source/'jobs'
            jobs.mkdir(parents=True)
            files={}
            for name in ('sessions','coverage','cost','calibration','contrasts'):
                f=source/(name+'.csv')
                f.write_text('fixture')
                files[f.name]=bridge.digest(f)
            tasks={}
            for i in range(2268):
                f=jobs/f'{i:04d}.json.gz'
                f.write_bytes(str(i).encode())
                tasks[f.name]=bridge.digest(f)
            (source/'complete.json').write_text(json.dumps(dict(stage=13,files=files,tasks=tasks)))
            def layout(dest):
                (dest/'extensions/evidence').mkdir(parents=True)
            with patch.object(bridge,'ROOT',home),patch.object(bridge,'scaffold',layout):
                target=bridge.prepare(source)/'extensions/evidence/13'
            self.assertEqual(bridge.inputs(source),bridge.inputs(target))
            # Exercise the generated first cell in a fresh interpreter. Fixtures
            # test paths and integrity only and never reach the scientific gate.
            with tempfile.TemporaryDirectory() as tmp:
                checkout=Path(tmp).resolve()
                bridge.scaffold(checkout)
                first=assembled()[1][1].replace('REBUILD=False','REBUILD=True')
                first=first.replace("search_folder=root/'extensions/rebuild13'",
                                    'search_folder=Path('+repr(str(source))+')')
                script=first+"\nassert root.parent==Path.cwd()/'runs'\nassert (root/'extensions/evidence/13/complete.json').is_file()"
                subprocess.run([sys.executable,'-B','-c',script],cwd=checkout,
                               stdout=subprocess.DEVNULL,check=True)
            (target/'jobs/0123.json.gz').write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError,'trace changed'):
                bridge.inputs(target)
            (source/'coverage.csv').write_text('changed')
            with self.assertRaisesRegex(ValueError,'table changed'):
                bridge.inputs(source)

    def test_rebuild_cell(self):
        cells=assembled()
        first=cells[1][1]
        self.assertLess(first.index('root=create('),first.index('import game21'))
        self.assertIn('w.ROOT==m.ROOT==root',first)
        self.assertIn('REBUILD=False',first)
        for i,(kind,code) in enumerate(cells):
            if kind=='c':
                compile(code,str(i),'exec')

    def test_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d).resolve()
            bridge.scaffold(p)
            self.assertFalse((p/'extensions/evidence/21').exists())
            self.assertFalse((p/'extensions/evidence/13').exists())
            script="""from pathlib import Path
import worker21,merge21,search13
here=Path.cwd()
assert search13.OUT==here/'extensions/evidence/13'
assert merge21.EXT==here/'extensions'
assert worker21.ROOT==here
assert worker21.OUT==here/'extensions/evidence/21'
assert search13.parent()==EXPECTED
assert len(search13.schedule())==756
assert len(search13.signature(13))==64
worker21.inputs()
"""
            env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(p/'src'),str(p/'extensions/scripts')]))
            subprocess.run([sys.executable,'-B','-c',script.replace('EXPECTED',repr(
                'a3f3256e0c3cb0d1dc23d6cd74617966552ebc74777d8ee869ae440ee51ff2d6'))],
                cwd=p,env=env,check=True)


if __name__=='__main__':
    unittest.main()
