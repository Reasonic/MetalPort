import importlib.util
from pathlib import Path
import tempfile
import unittest

import torch

from metalport.runtime import Unsupported
from metalport.sharding import _interval, _read, GatedMLPShard


class Shards(unittest.TestCase):
    def test_partitions(self):
        for width,world in ((7,2),(11,5),(3,3)):
            rows=[i for rank in range(world) for i in range(*_interval(width,rank,world))]
            self.assertEqual(rows,list(range(width)))
        for args in ((2,0,3),(0,0,1),(3,2,2),(2,-1,1)):
            with self.assertRaises(Unsupported):
                _interval(*args)

    @unittest.skipUnless(importlib.util.find_spec('safetensors'),'optional safetensors')
    def test_slices(self):
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'tiny.safetensors'
            data={'g':torch.randn(7,5),'u':torch.randn(7,5),'d':torch.randn(5,7)}
            save_file(data,str(path))
            parts=[_read(path,tuple(data),i,3,'cpu') for i in range(3)]
            self.assertEqual(len({part[0] for part in parts}),1)
            for i,key in enumerate(data):
                torch.testing.assert_close(torch.cat([part[2][i] for part in parts],dim=int(i==2)),data[key])
            for names in (('u','d','g'),('u','u','d'),('g','u')):
                with self.assertRaises(Unsupported):
                    _read(path,names,0,2,'cpu')
            if not torch.distributed.is_initialized():
                with self.assertRaises(Unsupported):
                    GatedMLPShard(path,tuple(data),'cpu')


@unittest.skipUnless(importlib.util.find_spec('safetensors'),'optional safetensors')
class ShardManifest(unittest.TestCase):
    def setUp(self):
        from safetensors.torch import save_file
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'tiny.safetensors'
        self.layers=[('g0','u0','d0'),('g1','u1','d1')]
        self.data={k:torch.randn((5,7) if k.startswith('d') else (7,5)) for row in self.layers for k in row}
        save_file(self.data,str(self.path))

    def test_many_hashes_once_and_preserves_slices(self):
        from unittest.mock import patch
        from metalport.sharding import _digest,_read_many
        with patch('metalport.sharding._digest',wraps=_digest) as digest:
            sig,parts=_read_many(self.path,self.layers,0,2,'cpu')
            digest.assert_called_once()
        other,rest=_read_many(self.path,self.layers,1,2,'cpu')
        self.assertEqual(sig,other)
        self.assertNotEqual(sig,_read_many(self.path,self.layers[::-1],0,2,'cpu')[0])
        for row,a,b in zip(self.layers,parts,rest):
            self.assertEqual(a[0],b[0])
            for i,key in enumerate(row):
                torch.testing.assert_close(torch.cat((a[2][i],b[2][i]),dim=int(i==2)),self.data[key])

    def test_rejects_malformed_or_changed_manifest(self):
        from unittest.mock import patch
        from metalport.sharding import _read_many,_read
        for bad in ([],self.layers*2,[('g0','u0')],[('g0','u0',None)],['abc']):
            with self.assertRaises(Unsupported):
                _read_many(self.path,bad,0,2,'cpu')
        def modified(*args,**kw):
            result=_read(*args,**kw)
            self.path.touch()
            return result
        with patch('metalport.sharding._read',side_effect=modified),self.assertRaises(Unsupported):
            _read_many(self.path,self.layers,0,2,'cpu')
        if not torch.distributed.is_initialized():
            with self.assertRaises(Unsupported):
                GatedMLPShard.load_many(self.path,self.layers,'cpu')

    def test_many_files_and_scale_contract(self):
        from safetensors.torch import save_file
        from metalport.sharding import _read_many
        other=self.path.with_name('other.safetensors')
        save_file({k:v+1 for k,v in self.data.items()},str(other))
        paths=[self.path,other]
        layers=[self.layers[0]]*2
        sig,parts=_read_many(paths,layers,0,2,'cpu')
        self.assertNotEqual(sig,_read_many(paths[::-1],layers,0,2,'cpu')[0])
        torch.testing.assert_close(parts[0][2][0]+1,parts[1][2][0])
        for files,scales in [(paths[:1],None),(paths,[]),(paths,layers),(paths,[layers[0]]),
                             ([self.path,self.path],None)]:
            with self.assertRaises(Unsupported):
                _read_many(files,layers,0,2,'cpu',scale_layers=scales)
