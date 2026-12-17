import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


class ExportCacheTests(unittest.TestCase):
    def test_persistence_worker_changes_and_bad_cache(self):
        from metalport.compiler import jit, export_cache

        self.addCleanup(jit._specialize.cache_clear)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("os.environ", METALPORT_TRITON_CACHE=tmp),
        ):
            worker = Path(tmp) / "worker.py"
            worker.write_text("# a")
            cmd = (sys.executable, str(worker))
            loc = export_cache.location(cmd)
            req = json.dumps(dict(entry="a", source="example", constants={}, warps=2, fusion=True))
            payload = dict(
                name="a",
                digest=hashlib.sha256(b"example").hexdigest(),
                constants={},
                warps=2,
                fusion=True,
            )
            file = export_cache.entry(loc, req)
            self.assertNotEqual(
                file, export_cache.entry(loc, req.replace('"warps": 2', '"warps": 4'))
            )
            with (
                patch.object(jit, "TritonKernel", side_effect=lambda x: x),
                patch.object(jit.subprocess, "run") as run,
            ):
                run.return_value.returncode = 0
                run.return_value.stderr = ""
                run.return_value.stdout = json.dumps(payload)
                for _ in range(2):
                    jit._specialize.cache_clear()
                    self.assertEqual(jit._specialize(cmd, req, loc), payload)
                self.assertEqual(run.call_count, 1)
                file.write_bytes(b"broken")
                jit._specialize.cache_clear()
                self.assertEqual(jit._specialize(cmd, req, loc), payload)
                self.assertEqual(run.call_count, 2)
                export_cache.write(file, json.dumps(dict(payload, warps=4)))
                jit._specialize.cache_clear()
                self.assertEqual(jit._specialize(cmd, req, loc), payload)
                self.assertEqual(run.call_count, 3)
                worker.write_text("# b")
                loc2 = export_cache.location(cmd)
                self.assertNotEqual(loc2, loc)
                self.assertEqual(jit._specialize(cmd, req, loc2), payload)
                self.assertEqual(run.call_count, 4)
