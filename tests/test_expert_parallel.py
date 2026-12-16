import hashlib
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from metalport.expert_parallel import _load, _manifest
from metalport.runtime import Unsupported


class ExpertOwnership(unittest.TestCase):
    keys = ('g', 'u', 'd')

    def test_signature(self):
        owners = {0: (0, 'a'*64), 8: (1, 'b'*64)}
        def table(rank, spec, local, keys=self.keys):
            return _manifest(spec, local, rank, 2, keys, None, 128, 12)
        self.assertEqual(table(0, owners, {0: 'here'}),
                         table(1, dict(reversed(list(owners.items()))), {8: 'there'}))
        for spec, paths in [(owners, {}), (owners, {0: 'a', 8: 'b'}),
                            ({True: (1, 'a'*64)}, {}), ({0: (2, 'a'*64)}, {}),
                            ({0: (1, 'x'*64)}, {}), ({0: (False, 'a'*64)}, {0: 'a'})]:
            with self.assertRaises(Unsupported):
                table(0, spec, paths)
        with self.assertRaises(Unsupported):
            table(0, owners, {0:'a'}, ('u', 'u', 'd'))

    @unittest.skipUnless(importlib.util.find_spec('safetensors'), 'optional safetensors')
    def test_local_file(self):
        from safetensors.torch import save_file
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / 'expert.safetensors'
            save_file({k: torch.eye(12) for k in self.keys}, file)
            sha = hashlib.sha256(file.read_bytes()).hexdigest()
            def load(digest, hidden):
                return _load(file, digest, self.keys, None, 128, hidden, 'cpu')
            for w in load(sha, 12):
                torch.testing.assert_close(w, torch.eye(12))
            with self.assertRaisesRegex(Unsupported, 'hidden'):
                load(sha, 8)
            with self.assertRaisesRegex(Unsupported, 'digest'):
                load('0'*64, 12)
