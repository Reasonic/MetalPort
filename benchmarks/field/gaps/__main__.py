"""Fetch the hash-locked field inputs. Inspect those sources before running."""

from . import LOCK, source

for filename in LOCK:
    source(filename, fetch=True)
    print("verified", filename)
