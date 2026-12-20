"""Read the unmodified 671B inference checkpoint one contiguous range at a time."""

import hashlib
import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REVISION = "e815299b0bcbac849fa540c768ef21845365c9eb"
BASE = f"https://huggingface.co/deepseek-ai/DeepSeek-V3/resolve/{REVISION}/"
HEADER_SHA = "dfe1c48786738c41022fd7ede15e8153e39f7d2464a55c479f1d0c3cecdd719d"
INDEX_SHA = "a2c5d238ab1e8301a117336e9797e0d3551cb8f6dc9dc787318b23d8f54c9248"
TOKENIZER_SHA = "621ac2e32d0dba658404412318818aaa8ce8cda492e59830109d8da6b517fb41"


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def shard(k):
    return f"model-{k:05d}-of-000163.safetensors"


def download(path, name, limit, span=None):
    with tempfile.TemporaryDirectory(dir=path.parent) as td:
        tmp = Path(td) / "part"
        headers = Path(td) / "headers"
        cmd = [
            "curl",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "-fsSL",
            "--connect-timeout",
            "15",
            "--max-time",
            "180",
            "--retry",
            "3",
            "--max-filesize",
            str(limit),
            "-D",
            str(headers),
            "-o",
            str(tmp),
        ]
        url = BASE + name
        if span:
            start, end = span
            cmd.extend(["--range", f"{start}-{end - 1}"])
            url += f"?part={start}-{end - 1}"
        subprocess.run([*cmd, url], check=True)
        if span:
            ranges = re.findall(
                r"^content-range:\s*bytes (\d+)-(\d+)/\d+\s*$",
                headers.read_text(),
                re.I | re.M,
            )
            verify(
                ranges
                and ranges[-1] == (str(start), str(end - 1))
                and tmp.stat().st_size == end - start,
                "Wrong checkpoint byte range",
            )
        os.replace(tmp, path)


class Checkpoint:
    def __init__(self, root, online=False, lock=None):
        self.root = Path(root)
        self.online = online
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = lock
        self.verified = set()
        self.tensors = {}
        self.groups = {}

        def init(path, name, sha):
            if online and not path.exists():
                download(path, name, 10000000)
            verify(digest(path) == sha, "Wrong checkpoint file")

        ip = self.root / "index.json"
        init(ip, "model.safetensors.index.json", INDEX_SHA)
        init(self.root / "tokenizer.json", "tokenizer.json", TOKENIZER_SHA)
        index = json.loads(ip.read_bytes())["weight_map"]

        def header(k):
            path = self.root / f"h{k}.bin"
            if online and not path.exists():
                download(path, shard(k), 1048576, (0, 1048576))
            verify(path.stat().st_size <= 1048576, "Oversized header")
            data = path.read_bytes()
            end = 8 + int.from_bytes(data[:8], "little")
            verify(8 < end <= len(data) <= 1048576, "Bad header size")
            return data[:end]

        with ThreadPoolExecutor(6) as pool:
            headers = list(pool.map(header, range(1, 164)))
        verify(
            hashlib.sha256(b"".join(headers)).hexdigest() == HEADER_SHA,
            "Wrong checkpoint headers",
        )
        for k, data in enumerate(headers, 1):
            for key, v in json.loads(data[8:]).items():
                if key == "__metadata__":
                    continue
                verify(
                    key not in self.tensors and index[key] == shard(k), "Index mismatch"
                )
                a, b = v["data_offsets"]
                self.tensors[key] = (
                    k,
                    len(data) + a,
                    len(data) + b,
                    v["shape"],
                    v["dtype"],
                )
                fields = key.split(".")
                if key.startswith("model.layers."):
                    layer = int(fields[2])
                    if layer >= 61:
                        continue  # auxiliary multi-token prediction head
                    expert = (
                        int(fields[5]) if fields[3:5] == ["mlp", "experts"] else None
                    )
                else:
                    layer = -1 if key == "model.embed_tokens.weight" else 61
                    expert = None
                self.groups.setdefault((layer, expert), []).append(key)
        verify(self.tensors.keys() == index.keys(), "Missing weights")

    def spans(self, group):
        spans = []
        for k, a, b, _, _ in sorted(self.tensors[name] for name in self.groups[group]):
            if spans and spans[-1][0] == k and spans[-1][2] == a:
                spans[-1] = (k, spans[-1][1], b)
            else:
                spans.append((k, a, b))
        for k, lo, hi in spans:
            for start in range(lo, hi, 65000000):
                yield k, start, min(hi, start + 65000000)

    def fetch(self, span):
        k, a, b = span
        verify(1 <= k <= 163 and 0 <= a < b and b - a <= 65000000, "Invalid range")
        path = self.root / f"{k}-{a}-{b}"
        if self.lock is not None:
            verify(path.name in self.lock, "Range absent from pinned inference path")
        if not path.exists():
            if not self.online:
                raise FileNotFoundError(path)
            download(path, shard(k), b - a, (a, b))
        verify(path.stat().st_size == b - a, "Truncated checkpoint range")
        if self.lock is not None:
            state = path.stat()
            identity = (path.name, state.st_ino, state.st_mtime_ns, state.st_ctime_ns)
            if identity not in self.verified:
                verify(digest(path) == self.lock[path.name], "Range digest mismatch")
                self.verified.add(identity)
        return path

    def prefetch(self):
        spans = [s for layer in range(-1, 62) for s in self.spans((layer, None))]
        print(len(spans), sum(b - a for k, a, b in spans), flush=True)
        with ThreadPoolExecutor(6) as pool:
            for i, p in enumerate(pool.map(self.fetch, spans)):
                print(i, p.name, flush=True)


if __name__ == "__main__":
    import sys

    Checkpoint(sys.argv[1], online=True).prefetch()
