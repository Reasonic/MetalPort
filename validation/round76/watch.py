"""Provide a process deadline independent of the native event loop."""
import subprocess
import sys
from pathlib import Path

subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('measure.py')),sys.argv[1]],
               check=True,timeout=25)
