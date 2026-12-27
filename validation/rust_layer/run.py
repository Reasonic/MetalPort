"""Run the resident bench only in an idle window. Recheck between cases."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import time

from validation.gguf import improvement_loop as guard


class Monitor(guard.Availability):
    def check(self, owner=None):
        # A room controller can be alive between render processes.
        pattern = (r"(^|[ /])(render_room[.]py|frozen/final/full[.]sh|"
                   r"[Bb]lender|ffmpeg|cosmic-zoom)( |$)")
        if subprocess.run(["pgrep", "-f", pattern], stdout=subprocess.DEVNULL).returncode != 1:
            return "Renderer or render controller active"
        if guard.hold():
            raise SystemExit("Manual hold")
        return super().check(owner)


def run_case(root, tag, cmd, monitor):
    tmp = root / (tag + ".tmp")
    log = root / (tag + ".log")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("MP_", "GGML_", "LLAMA_", "DYLD_"))}
    with tmp.open("w") as out, log.open("w") as err:
        with subprocess.Popen(cmd, env=env, stdout=out, stderr=err, start_new_session=True) as p:
            deadline = time.monotonic() + 300
            try:
                while p.poll() is None:
                    try:
                        p.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        if time.monotonic() > deadline:
                            raise TimeoutError(tag)
                        if reason := monitor.check(p.pid):
                            return reason
            finally:
                guard.terminate(p)
            if p.returncode:
                raise SystemExit(f"{tag} exited {p.returncode}. Inspect {log}")
    tmp.replace(root / (tag + ".csv"))
    print(next(row for row in log.read_text().splitlines() if row.startswith("PASS ")), flush=True)


def bench(root, cases, rounds, timeout):
    deadline = time.monotonic() + timeout
    previous = None

    def log(msg):
        nonlocal previous
        if msg != previous:
            print(time.strftime("%H:%M:%S"), msg, flush=True)
            previous = msg

    guard.GUARD.mkdir(parents=True, exist_ok=True)
    while cases and time.monotonic() < deadline:
        if guard.hold():
            raise SystemExit("Manual hold")
        monitor = Monitor()
        with (guard.GUARD / "guard.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                log("Waiting for GPU lock")
                time.sleep(4)
                continue
            since = time.monotonic()
            while time.monotonic() < deadline:
                reason = monitor.check()
                if reason:
                    log(reason)
                    break
                if time.monotonic() - since >= guard.IDLE and not monitor.high:
                    break
                log("Checking idle interval")
                time.sleep(2)
            else:
                break
            while cases and not reason:
                model, n = cases[0]
                tag = f"{model}-{n}"
                reason = monitor.check() or guard.pressure()
                if not reason:
                    log("Measuring " + tag)
                    cmd = [root / "layer", root / model, str(n), str(rounds)]
                    reason = run_case(root, tag, cmd, monitor)
                if reason:
                    log(reason)
                    break
                cases.pop(0)
        if cases:
            time.sleep(6)
    if cases:
        raise SystemExit(f"Waiting for resources. Remaining {cases}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(".cache/rust_layer"))
    models = ["smol", "q25", "projection"]
    p.add_argument("--models", nargs="+", choices=models, default=models)
    p.add_argument("--lengths", type=int, nargs="+", default=[4, 17, 128, 512, 2048])
    p.add_argument("--rounds", type=int, default=32)
    p.add_argument("--timeout", type=int, default=10800)
    args = p.parse_args()
    bench(args.root, [(m, n) for n in args.lengths for m in args.models], args.rounds, args.timeout)
