"""Checks for the archive replay in chapters 13 and 21. OpenAI Codex assisted."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import io
import json
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import trace_archive as a


def sample(stage,j):
    if stage==13:
        return f'{j:04}.json.gz',gzip.compress(json.dumps(dict(id=j)).encode(),mtime=0)
    buf=io.BytesIO()
    np.savez_compressed(buf,meta=json.dumps(dict(job=j)))
    return f'{j:03}.npz',buf.getvalue()


class Archives(unittest.TestCase):
    def test_round_trip(self):
        for stage in [13,21]:
            with self.subTest(stage=stage),TemporaryDirectory() as tmp:
                folder=Path(tmp)
                src=folder/'jobs'
                dst=folder/'recovered'
                src.mkdir()
                dst.mkdir()
                inventory={}
                for j in range(4):
                    name,raw=sample(stage,j)
                    inventory[name]=sha256(raw).hexdigest()
                    (src/name).write_bytes(raw)
                parts=list(a.chunks(inventory,3))
                self.assertEqual([n for n,_ in parts],['0000-0002.zip','0003-0003.zip'])
                for part,names in parts:
                    path=folder/part
                    path.write_bytes(a.archive_bytes(folder,stage,names,inventory))
                    a.read_archive(path,stage,names,inventory,dst)
                    with self.assertRaises(FileExistsError):
                        a.read_archive(path,stage,names,inventory,dst)
                    with self.assertRaises(ValueError):
                        a.read_archive(path,stage,names+['wrong'],inventory)
                    with self.assertRaises(ValueError):
                        a.read_archive(path,stage,names,{**inventory,names[0]:'0'*64})
                for name in inventory:
                    self.assertEqual((src/name).read_bytes(),(dst/name).read_bytes())

    def test_attribution_scratch_is_inside_extensions(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from gp_core import local
        def collect(folder,out):
            self.assertEqual(folder,out)
            self.assertTrue((local(out)/'jobs').is_dir())
            self.assertTrue((out/'gate.json').is_file())
            return {'sample':np.array([1,2])}
        with TemporaryDirectory(dir=a.EXT) as tmp:
            root=Path(tmp)
            data=root/'evidence/21'
            (data/'result').mkdir(parents=True)
            (data/'gate.json').write_text('{}')
            np.savez(data/'result/panel.npz',sample=[1,2])
            fake=SimpleNamespace(collect=collect,review=lambda f,full: self.assertTrue(full))
            with patch.object(a,'EXT',root), patch.object(a,'process'), patch.dict(sys.modules,merge21=fake):
                a.reconcile(21)

    def test_parent_receipt(self):
        buf=io.BytesIO()
        np.savez_compressed(buf,meta=json.dumps(dict(job=1,gate='a'*64)))
        raw=buf.getvalue()
        a.inspect_job(21,'001.npz',raw,sha256(raw).hexdigest(),'a'*64)
        with self.assertRaises(ValueError):
            a.inspect_job(21,'001.npz',raw,sha256(raw).hexdigest(),'b'*64)

    def test_wrong_identity(self):
        for stage in [13,21]:
            _,raw=sample(stage,2)
            with self.assertRaises(ValueError):
                a.inspect_job(stage,sample(stage,1)[0],raw,sha256(raw).hexdigest())

    def test_metadata(self):
        raw=gzip.compress(b'{"id":0,"path":"/home/example"}')
        with self.assertRaises(ValueError):
            a.inspect_job(13,'0000.json.gz',raw,sha256(raw).hexdigest())

    def test_incomplete_inventory(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/'complete.json').write_text('{"stage":13,"tasks":{},"files":{}}')
            with self.assertRaises(ValueError):
                a.metadata(folder,13)


if __name__=='__main__':
    unittest.main()
