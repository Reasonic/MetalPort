"""Local MetalPort resource-aware coordinator. Run from the project checkout."""

from __future__ import annotations

import argparse
import fcntl
import json
import hashlib
import math
import os
import plistlib
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / ".cache/improvement-loop"
GUARD = ROOT / ".cache/verify1222/post"
PREVIOUS = ROOT / ".cache/overnight-20261222"
ZONE = ZoneInfo("America/Los_Angeles")
CPU_LIMIT = 0.40
GPU_LIMIT = 0.15
INTERVAL = 7200
IDLE = 120


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@contextmanager
def exclusive(path):
    with path.open("a") as fp:
        try:
            fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Busy: {path.name}. No second run started.") from None
        yield fp


def initialize(first):
    return dict(
        first=first,
        queue=[],
        active_seconds=0.0,
        continuous_since=time.time(),
        sent=[],
        history=[],
        phase="waiting for available resources",
    )


def enable_continuous(state, now):
    if "continuous_since" not in state:
        state["active_seconds"] = sum(state.pop("activity", []))
        state["continuous_since"] = now
        state["phase"] = "waiting for available resources"


def schedule(state, now):
    """Only reports use a clock. Carry actual benchmark time across days."""
    due = []
    local = datetime.fromtimestamp(now, ZONE)
    morning = local.replace(hour=6, minute=0, second=0, microsecond=0)
    if local < morning:
        morning -= timedelta(days=1)
    if morning.timestamp() > state["continuous_since"]:
        due.append(f"morning-{morning.date()}")
    checkpoint = int(state["active_seconds"] // INTERVAL)
    if checkpoint:
        due.append(f"progress-{checkpoint}")
    return dict(mode="continuous", due=[key for key in due if key not in state["sent"]])


def status(state, now):
    window = schedule(state, now)
    return dict(
        **window,
        phase=state["phase"],
        paused=(HOME / "PAUSE").exists(),
        active_minutes=round(state["active_seconds"] / 60, 1),
        next=state["queue"][0] if state["queue"] else None,
        pending=len(state["queue"]),
        shelved_area=state.get("shelved_area"),
        misses=state.get("misses", {}),
        completed=len(state["history"]),
        recent=state["history"][-3:],
    )


def validate_name(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name):
        raise ValueError("Use a short alphanumeric name without paths")
    return name


def enqueue(state, job):
    for k in ("id", "candidate", "control", "area"):
        validate_name(job[k])
    if job.get("builder"):
        validate_name(job["builder"])
        if not job["builder"].startswith("build_"):
            raise ValueError("Expected a GGUF build module")
        builder = HOME / "lab/validation/gguf" / (job["builder"] + ".py")
        if builder.is_symlink():
            raise ValueError("Use a regular builder file")
        content = builder.read_bytes()
        job["builder_sha256"] = hashlib.sha256(content).hexdigest()
    if job["candidate"] == job["control"] or not job["hypothesis"].strip():
        raise ValueError("Expected one distinct change and its rationale")
    if (
        not all(
            math.isfinite(job[k]) and job[k] > 0
            for k in ("seconds", "confidence", "effort")
        )
        or job["confidence"] > 1
    ):
        raise ValueError("Invalid opportunity estimate")
    key = f"{job['candidate']} vs {job['control']}"
    if key in state.get("prior", {}):
        raise ValueError("Comparison already in the prior experiment ledger")
    if job["area"] == "profile":
        raise ValueError("Reserved for automatic profiles")
    if job["area"] == state.get("shelved_area"):
        raise ValueError("Switch areas after three misses")
    for old in state["queue"] + state["history"] + state.get("shelved", []):
        if old["id"] == job["id"] or (old["control"], old["candidate"]) == (
            job["control"],
            job["candidate"],
        ):
            raise ValueError("Experiment already registered")
    if job.get("builder"):
        snapshot = HOME / "runs" / job["id"] / "builder.py"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        tmp = snapshot.with_suffix(".tmp")
        tmp.write_bytes(content)
        tmp.replace(snapshot)
    job["score"] = round(job["seconds"] * job["confidence"] / job["effort"], 6)
    state["queue"].append(job)
    state["queue"].sort(key=lambda x: -x["score"])


def render_check():
    # The render controller can be alive while Blender is between frames.
    try:
        from importlib.util import module_from_spec, spec_from_file_location

        def read(path):
            spec = spec_from_file_location(path.stem, path)
            mod = module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod

        active = read(PREVIOUS / "wait_render.py").active()
        if "unknown" in active:
            return "process visibility unavailable"
        if active or not read(GUARD / "guard.py").idle():
            return "renderer or encoder active"
    except Exception:
        return "guard unavailable"
    return None


def sample_resources(owner=None):
    """Return competing CPU load, Metal counters and explicit job holds."""
    raw = subprocess.check_output(
        ["ps", "-Aww", "-o", "pid=,pgid=,pcpu=,comm=,args="],
        text=True,
        errors="replace",
        timeout=5,
    )
    if len(raw.splitlines()) < 60:
        raise ValueError("Insufficient process visibility")
    own = set()
    cpu = 0.0
    for line in raw.splitlines():
        fields = line.split(None, 4)
        if len(fields) < 4:
            continue
        pid, group, usage, command = fields[:4]
        if int(group) == owner:
            own.add(int(pid))
            continue
        cpu += float(usage)
        name = Path(command).name.lower()
        if name in {
            "metalport-engine",
            "llama-bench",
            "llama-server",
            "llama-cli",
            "blender",
            "ffmpeg",
            "cosmic-zoom",
        }:
            return "other GPU job active", 0, {}
        if (
            name.startswith(("python", "bash", "zsh", "sh"))
            and len(fields) > 4
            and re.search(
                r"(?:^|[ /])final/(?:blanket_sim|bed_dump|frender|preview|render|encode)[.]",
                fields[4],
            )
        ):
            return "animation controller active", 0, {}
    cores = os.cpu_count()
    if not cores or not math.isfinite(cpu):
        raise ValueError("Invalid CPU sample")
    clients = plistlib.loads(
        subprocess.check_output(
            ["ioreg", "-a", "-r", "-c", "IOGPUDeviceUserClient", "-d", "1"], timeout=5
        )
    )
    counters = {}
    for client in clients:
        match = re.match(r"pid (\d+),", client.get("IOUserClientCreator", ""))
        if not match or int(match[1]) in own:
            continue
        values = [
            entry["accumulatedGPUTime"]
            for entry in client.get("AppUsage", [])
            if "accumulatedGPUTime" in entry
        ]
        if values:
            counters[client["IORegistryEntryID"]] = sum(values)
    if not counters:
        raise ValueError("GPU counters unavailable")
    return None, cpu / (cores * 100), counters


class Availability:
    """Use two consecutive high-load samples to ignore short desktop bursts."""

    def __init__(self):
        self.last = None
        self.high = 0

    def check(self, owner=None):
        if reason := render_check():
            return reason
        try:
            reason, cpu, current = sample_resources(owner)
            if reason:
                return reason
            now = time.monotonic()
            gpu = 0.0
            if self.last:
                previous, then = self.last
                elapsed = now - then
                if elapsed <= 0 or elapsed > 15:
                    return "sampling interrupted"
                shared = current.keys() & previous.keys()
                if not shared:
                    return "GPU counters unavailable"
                gpu = sum(max(0, current[k] - previous[k]) for k in shared) / (
                    1e9 * elapsed
                )
            self.last = current, now
            self.high = self.high + 1 if cpu >= CPU_LIMIT or gpu >= GPU_LIMIT else 0
            if self.high >= 2:
                return "competing CPU or GPU load"
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
            plistlib.InvalidFileException,
        ):
            return "resource visibility unavailable"
        return None


def preflight():
    monitor = Availability()
    for i in range(3):
        if reason := hold() or monitor.check() or pressure():
            return reason
        if i < 2:
            time.sleep(1)
    return "Resource checks passed"


def pressure():
    try:
        result = subprocess.run(
            ["memory_pressure", "-Q"],
            capture_output=True,
            text=True,
            timeout=6,
            check=True,
        )
        found = re.search(r"free percentage:\s*(\d+)%", result.stdout)
        if (
            not found
            or int(found[1]) < 5
            or shutil.disk_usage(HOME).free < 12 * 1024**3
        ):
            return "resource hold"
    except (OSError, subprocess.SubprocessError):
        return "memory pressure unknown"
    return None


def hold():
    if (HOME / "PAUSE").exists():
        return "manual pause"
    return None


def terminate(child):
    if child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        except ProcessLookupError:
            child.wait()


def review(state, verdict):
    """Move the measured candidate into history and force a change of area on three misses."""
    job = state["queue"].pop(0)
    state["history"].append({**job, **verdict})
    area = job["area"]
    if area == "profile":
        return
    if area != state.get("shelved_area"):
        state.pop("shelved_area", None)
    misses = state.setdefault("misses", {})
    misses[area] = 0 if verdict["decision"] == "eligible" else misses.get(area, 0) + 1
    if misses[area] < 3:
        return
    misses[area] = 0
    state["shelved_area"] = area
    state.setdefault("shelved", []).extend(
        x for x in state["queue"] if x["area"] == area
    )
    state["queue"] = [x for x in state["queue"] if x["area"] != area]
    state["queue"].insert(
        0,
        dict(
            id=f"profile-{len(state['history'])}",
            candidate="components",
            control="control",
            area="profile",
            hypothesis="Reprofile both fixtures after three misses in " + area,
            effort=4,
            score=1e12,
        ),
    )


def run(state):
    path = HOME / "state.json"

    def record(msg):
        if state["phase"] != msg:
            with (HOME / "events.log").open("a") as fp:
                print(datetime.now(ZONE).isoformat(timespec="seconds"), msg, file=fp)
        state.update(phase=msg, updated=time.time())
        save(path, state)
        write_report(state)
        return msg

    if reason := hold():
        return record(reason)
    if not state["queue"]:
        return record("needs PM assignment")
    monitor = Availability()
    job = state["queue"][0]
    folder = HOME / "runs" / job["id"]
    folder.mkdir(parents=True, exist_ok=True)
    with exclusive(GUARD / "guard.lock") as gpu:
        record("checking idle interval")
        start = time.monotonic()
        while True:
            reason = hold() or monitor.check()
            if reason:
                return record(reason)
            if time.monotonic() - start >= IDLE and not monitor.high:
                break
            time.sleep(2)
        if reason := pressure() or hold() or monitor.check():
            return record(reason)
        save(folder / "job.json", job)
        record("running " + job["id"])
        last = started = time.monotonic()
        deadline = started + max(1, 2700 - job.get("spent", 0))
        memcheck = started + 30
        with (folder / "worker.log").open("a") as log:
            env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith(("MP_", "LLAMA_"))
            }
            env["MP_LOOP_GUARD_FD"] = str(gpu.fileno())
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "validation.gguf.improvement_trial",
                    job["id"],
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=env,
                pass_fds=(gpu.fileno(),),
            )
            try:
                reason = None
                while True:
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
                    t = time.monotonic()
                    reason = hold() or monitor.check(proc.pid)
                    if not reason and t >= memcheck:
                        reason = pressure()
                        memcheck = t + 30
                    if reason:
                        break
                    dt = min(5, t - last)
                    state["active_seconds"] += dt
                    job["spent"] = job.get("spent", 0) + dt
                    last = t
                    save(path, state)
                    if proc.poll() is not None:
                        break
                    if t >= deadline:
                        reason = "timeout"
                        break
            finally:
                terminate(proc)
        if reason and reason != "timeout":
            return record(reason)
        result = folder / "result.json"
        if proc.returncode or not result.exists():
            verdict = dict(
                decision="blocked", reason=reason or f"worker exited {proc.returncode}"
            )
        else:
            verdict = load(result)
        review(state, verdict)
        return record(f"{job['id']} {verdict['decision']}")


def seed(state):
    from .improvement_trial import previous, old_pairs, manifest, ENGINE

    archive = previous()
    anchor = old_pairs("paired568v", "paired568")
    if len(anchor) != 8:
        raise ValueError("Expected four completed rounds per fixture")
    for x in anchor:
        for side in ("direct", "candidate"):
            if manifest(ENGINE / ("round5-" + x[side]["mode"])) != x[side]["manifest"]:
                raise ValueError("Archived build changed")
    enqueue(
        state,
        dict(
            id="finish-attention",
            candidate="paired568v",
            control="paired568",
            area="attention",
            hypothesis="Finish the interrupted sparse value prefetch comparison",
            seconds=0.3,
            confidence=0.5,
            effort=4,
        ),
    )
    enqueue(
        state,
        dict(
            id="paired-vs-current",
            candidate="paired56",
            control="control",
            area="dense",
            hypothesis="Measure the exact Q5 and Q6 schedules together against the unchanged worker",
            seconds=0.8,
            confidence=0.55,
            effort=20,
        ),
    )
    enqueue(
        state,
        dict(
            id="broadcast-gates",
            candidate="gates32",
            control="control",
            area="recurrence",
            builder="build_delta_broadcast",
            hypothesis="Share recurring gate loads across SIMD lanes",
            seconds=0.6,
            confidence=0.35,
            effort=25,
        ),
    )
    save(HOME / "runs/finish-attention/pairs.json", anchor)
    state["prior"] = archive


def write_report(state):
    window = status(state, time.time())
    lines = [
        "# MetalPort continuous improvement",
        "",
        "All times are Pacific. The GPU is reserved for rendering when a renderer is active.",
        "",
        f"**Current state**  {'Paused' if window['paused'] else window['phase']}",
        "",
        f"Active benchmark minutes  {window['active_minutes']}",
        "",
        "## Queue",
        "",
    ]
    lines.extend(
        f"{i}. **{j['id']}**  {j['hypothesis']} (estimated {j['effort']:g} min)"
        for i, j in enumerate(state["queue"], 1)
    )
    lines.extend(
        [
            "",
            "## Decisions",
            "",
            "| Experiment | Result | 16K saved | 32K saved | Reason |",
            "|---|---|---:|---:|---|",
        ]
    )

    def metric(r, k):
        row = r.get("workloads", {}).get(k)
        return (
            f"{row['median_savings_pct']:+.2f}% ({row['pairs']} pairs)" if row else "—"
        )

    for row in state["history"]:
        lines.append(
            f"| [{row['id']}](runs/{row['id']}/) | {row['decision']} | {metric(row, '16K')} | {metric(row, '32K')} | {row['reason']} |"
        )
    prior = state.get("prior", {})
    if prior:
        lines.extend(
            [
                "",
                "## Earlier evidence",
                "",
                f"{sum(x['pairs'] for x in prior.values())} complete pairs across {len(prior)} comparisons. Results below use the fixed-work gate. Experiments changing proposal work need separate evaluation.",
                "",
            ]
        )
        for name, row in prior.items():
            lines.append(f"- **{name}**  {row['pairs']} pairs. {row['reason']}.")
    tmp = HOME / f"report-{os.getpid()}.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(HOME / "report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    initial = subs.add_parser("init")
    initial.add_argument("--import-overnight", action="store_true")
    initial.add_argument(
        "first", type=lambda v: datetime.strptime(v, "%Y-%m-%d").date().isoformat()
    )
    add = subs.add_parser("add")
    for k in ("id", "candidate", "control", "area", "hypothesis"):
        add.add_argument(k)
    add.add_argument("--builder")
    for k in ("seconds", "confidence", "effort"):
        add.add_argument("--" + k, type=float, required=True)
    subs.add_parser("ack").add_argument("key")
    for cmd in ("status", "run", "pause", "resume", "preflight", "continuous"):
        subs.add_parser(cmd)
    args = parser.parse_args()
    HOME.mkdir(exist_ok=True, parents=True)
    path = HOME / "state.json"
    if args.action == "pause":
        (HOME / "PAUSE").touch()
        if path.exists():
            write_report(load(path))
        print("Manual pause set")
        return
    if args.action == "preflight":
        print(preflight())
        return
    if args.action == "status":
        print(json.dumps(status(load(path), time.time()), indent=2))
        return
    with exclusive(HOME / "coordinator.lock"):
        if args.action == "init":
            if path.exists():
                raise SystemExit("Already initialized")
            state = initialize(args.first)
            if args.import_overnight:
                seed(state)
        else:
            state = load(path)
        if args.action == "continuous":
            enable_continuous(state, time.time())
        if args.action == "run":
            print(run(state))
            return
        if args.action == "add":
            values = vars(args).copy()
            del values["action"]
            # Only newly assigned jobs. Preserve the old jobs and their pair files.
            values["discovery"] = True
            enqueue(state, values)
        if args.action == "resume":
            (HOME / "PAUSE").unlink(missing_ok=True)
        if args.action == "ack":
            if args.key not in schedule(state, time.time())["due"]:
                raise ValueError("Report not due")
            state["sent"].append(args.key)
        save(path, state)
        write_report(state)
        print(args.action, "OK")


if __name__ == "__main__":
    main()
