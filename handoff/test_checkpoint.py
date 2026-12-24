"""Exercise the transport without any vendor files or real solver jobs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import io
import os
import tarfile
import unittest

import checkpoint as cp


class Migration(unittest.TestCase):
    def test_roundtrip(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            source=root/'runs'
            store=root/'store'
            names=['forward/daily.parquet','calibration/mock/guarded/demo.json.gz']
            for name in names:
                path=source/name
                path.parent.mkdir(parents=True)
                path.write_bytes(b'public fixture')
            with patch.object(cp,'ROOT',root),patch.object(cp,'STORE',store),patch.object(
                    cp,'revision',return_value='pilot'),patch.object(cp,'audit',return_value=(names,True)),patch.dict(
                    os.environ,{'GNUPGHOME':str(root/'gnupg')}):
                (root/'gnupg').mkdir(mode=0o700)
                cp.export(names)
                key=store/'pilot.key'
                box=store/'pilot/baseline.tar.gpg'
                source.rename(root/'original')
                with self.assertRaises(ValueError):
                    cp.restore(box,key,'0'*64)
                with patch.object(cp,'audit',return_value=(names,False)),self.assertRaises(ValueError):
                    cp.restore(box,key,cp.digest(box))
                self.assertFalse((source/'forward').exists())
                cp.restore(box,key,cp.digest(box))
                for name in names:
                    self.assertEqual((source/name).read_bytes(),b'public fixture')
                with self.assertRaises(ValueError):
                    cp.restore(box,key,cp.digest(box))

    def test_paths(self):
        for name in ('../outside','/outside','forward/../../outside','quotes/raw'):
            with TemporaryDirectory() as tmp:
                stream=io.BytesIO()
                with tarfile.open(fileobj=stream,mode='w') as archive:
                    cp.add_bytes(archive,name,b'x')
                stream.seek(0)
                with self.assertRaises(ValueError):
                    cp.unpack(stream,Path(tmp),'test')


if __name__=='__main__':
    unittest.main()
