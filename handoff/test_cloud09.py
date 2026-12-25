"""Public-only launch, parity and date tests. OpenAI Codex assisted."""
from copy import deepcopy
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
import cloud09 as c


def fixture():
    return dict(status='converged',selected=0,loss=.25,
        starts=[dict(initial=[i]*5,exit='converged',params=[.04,2.,.04,.3,-.7],
                     loss=.25,actual=24) for i in range(3)],
        score=dict(status='priced',priced=2,predictions=[10.,9.]))


class CloudTests(unittest.TestCase):
    def test_same_date(self):
        original=fixture()
        other=deepcopy(original)
        other['score']['predictions'][0]+=c.TOL_P/2
        self.assertLess(c.compare(original,other)['loss_gap'],1e-9)
        for change in ('status','starts','score','selected','params','loss','count'):
            sample=deepcopy(original)
            if change=='status':
                sample['status']='failed'
            if change=='starts':
                sample['starts'].pop()
            if change=='score':
                sample['score']['predictions'][0]+=c.TOL_P*2
            if change=='selected':
                sample['selected']=2
            if change=='params':
                sample['starts'][2]['params'][0]+=.001
            if change=='loss':
                sample['loss']=float('nan')
            if change=='count':
                sample['score']['priced']=0
            with self.subTest(change=change),self.assertRaises((ValueError,AssertionError)):
                c.compare(original,sample)

    def test_test_year_closed(self):
        for month in ['202301','202312','202300','200912','202213',c.CONTROL,'2010/01','２０２２０２']:
            with self.assertRaises(ValueError):
                c.check_month(month)

    def test_two_queues(self):
        frame=pd.DataFrame(dict(d=['2022-12-01','2022-12-30']))
        jobs=c.split.tasks(frame,['202212'])
        self.assertEqual([(e,r.d) for e,r in jobs[:2]],[(e,'2022-12-30') for e in reversed(c.cal.ENGINES)])

    def test_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'gate.json'
            c.private_write(p,{'control':1})
            with self.assertRaises(FileExistsError):
                c.private_write(p,{'control':2})
            self.assertEqual(json.loads(p.read_text()),{'control':1})

    def test_locked_historical_month(self):
        days=pd.DataFrame(dict(d=['2010-01-04','2010-01-05','2010-02-01','2010-02-02',
                                  '2010-03-01','2010-03-02','2010-04-01','2010-04-02']))
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for engine in c.cal.ENGINES:
                for offset in (0,1):
                    (root/f'{engine}.{offset}.log').write_text(days.d[offset]+' '+engine+' converged\n')
            with patch.object(c.cal,'BASE',root),patch.object(c.split,'schedule',return_value=days),patch.object(
                    c.split,'workdir',return_value=root/'ledger'):
                c.preflight('201004')
                with self.assertRaises(ValueError):
                    c.preflight('201003')
                c.cal.save(c.split.receipt('scalar','2010-04-01'),{'status':'failed'})
                with self.assertRaises(ValueError):
                    c.preflight('201004')

    def test_host_metadata(self):
        c.COMPILER_DIR.mkdir(parents=True,exist_ok=True)
        ctx=c.context()
        self.assertTrue(ctx['compiler'] and ctx['code'] and ctx['packages'])
        self.assertEqual(ctx['threads']['OPENBLAS_NUM_THREADS'],'1')


if __name__=='__main__':
    unittest.main()
