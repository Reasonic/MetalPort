"""Optional local cache of trusted worker responses. Never stores tensor inputs."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

LIMIT = 32 << 20


def location(command):
    directory = os.getenv("METALPORT_TRITON_CACHE")
    if not directory or not Path(directory).expanduser().is_absolute():
        return None
    # Fingerprint once per imported JIT definition, outside the launch loop.
    executable = shutil.which(command[0])
    if not executable:
        return None
    paths = [Path(executable), Path(__file__).with_name("triton_export.py")]
    paths.extend(Path(arg) for arg in command[1:] if Path(arg).is_file())
    fingerprint = hashlib.sha256(json.dumps(["export-v1", command]).encode())
    for path in paths:
        fingerprint.update(str(path.resolve()).encode())
        fingerprint.update(hashlib.sha256(path.read_bytes()).digest())
    return Path(directory).expanduser().resolve(), fingerprint.digest()


def entry(location, request):
    directory, worker = location
    key = hashlib.sha256(worker + request.encode()).hexdigest()
    return directory / (key + ".json")


def read(path):
    try:
        with path.open("rb") as stream:
            data = stream.read(LIMIT + 1)
        if len(data) > LIMIT:
            return None
        envelope = json.loads(data)
        text = envelope["response"]
        if isinstance(text, str) and envelope["checksum"] == checksum(path, text):
            return json.loads(text)
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        pass
    return None


def checksum(path, text):
    return hashlib.sha256(path.stem.encode() + text.encode()).hexdigest()


def write(path, text):
    data = json.dumps(dict(response=text, checksum=checksum(path, text))).encode()
    if len(data) > LIMIT:
        return
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            try:
                f.write(data)
                f.close()
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
    except OSError:
        # Cache capacity should not turn a valid compilation into a failed launch.
        pass
