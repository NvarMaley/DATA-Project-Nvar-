"""Offline split and reject tests. OpenAI Codex assisted."""
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from unittest import TestCase,main
from unittest.mock import patch
import pandas as pd
import split09 as split


class SplitCase(TestCase):
    def test_boundary(self):
        self.assertEqual(split.months('202211','202212'),['202212','202211'])
        for bad in ('202300','202301','202313','202212/..','201000','200912'):
            with self.assertRaises(ValueError):
                split.months(bad,bad)

    def test_spawn(self):
        days=pd.DataFrame(dict(d=['2022-12-01','2022-12-02']))
        jobs=pickle.loads(pickle.dumps(split.tasks(days,['202212'])))
        self.assertEqual(len(jobs),4)
        self.assertEqual(jobs[0][1].d,'2022-12-02')
        self.assertEqual(len({(engine,r.d) for engine,r in jobs}),4)

    def test_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            dst=Path(tmp)/'result'
            split.put_new(dst,b'a')
            with self.assertRaises(FileExistsError):
                split.put_new(dst,b'b')
            self.assertEqual(dst.read_bytes(),b'a')

    def test_merge(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            days=pd.DataFrame(dict(d=['2021-01-04','2021-01-05','2021-02-01','2021-02-02',
                '2021-03-01','2021-03-02','2021-04-01','2021-04-02']))
            for e in split.cal.ENGINES:
                for i in (0,1):
                    (root/f'{e}.{i}.log').write_text(days.d[i]+' '+e+' converged\n')
            pack=root/'pack'
            with patch.object(split.cal,'BASE',root),patch.object(split,'schedule',return_value=days),patch.object(
                  split,'workdir',return_value=root/'pc'),patch.object(split,'validate'),patch.object(
                  split,'fit_reader',return_value=Path(__file__)),patch.object(split,'score_reader',return_value=Path(__file__)),patch.object(
                  split.cal,'signature',return_value={}):
                for e,row in split.tasks(days,['202104']):
                    split.cal.save(split.receipt(e,row.d),{'worker':dict(system='Linux')})
                split.collect('202104',pack)
                with patch.object(split,'workdir',return_value=root/'mac'):
                    f=next(pack.glob('*.gz'))
                    content=f.read_bytes()
                    f.write_bytes(b'bad')
                    with self.assertRaises(ValueError):
                        split.merge(pack)
                    self.assertFalse((root/'mac').exists())
                    f.write_bytes(content)
                    log=root/'scalar.0.log'
                    log.write_text('2021-03-01 scalar converged\n')
                    with self.assertRaises(ValueError):
                        split.merge(pack)
                    log.write_text('2021-01-04 scalar converged\n')
                    split.merge(pack)
                    self.assertEqual(len(list((root/'mac').glob('*/*.gz'))),4)
                    split.merge(pack)


if __name__=='__main__':
    main()
