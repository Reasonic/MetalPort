"""What MetalPort's own engine reports while it runs, for the server's log and its status.

The worker writes to a temporary file, so nothing here can hold it up. Its messages never hold text of a chat: the worker keeps to that,
see main() in core/worker.cpp.
"""

from collections import deque
from datetime import datetime
import os
import select
import threading
import time

MOST, MINUTE = 20, 60       # lines in the log in this many seconds, then only how many more there were
LENGTH = 300


class Messages:
    """The messages of all workers of one Engine."""

    def __init__(self, most=MOST, minute=MINUTE, clock=time.monotonic):
        self.last = None        # the newest one, also if the log left it out: {"text", "time"}
        self._most, self._minute, self._clock = most, minute, clock
        self._lock, self._say, self._early = threading.Lock(), None, deque(maxlen=most + 1)
        self._from, self._count, self._left = None, 0, 0

    def listen(self, say):
        """say gets each line from now on, and first those from the start of the engine."""
        with self._lock:
            self._say = say
            while self._early:
                self._tell(self._early.popleft())

    def _tell(self, line):
        if self._say is None:
            self._early.append(line)
            return
        try:
            self._say(line)
        except (OSError, ValueError):       # the terminal is gone
            pass

    def add(self, text, always=False):
        """always: also in the log if its minute is full."""
        text = " ".join("".join(c if c.isprintable() else " " for c in text).split())
        if not text:
            return
        text = text if len(text) <= LENGTH else text[:LENGTH] + "..."
        with self._lock:
            self.last = dict(text=text, time=datetime.now().astimezone().isoformat(timespec="seconds"))
            self._over()
            if self._from is None:
                self._from = self._clock()
            self._count += 1
            if self._count <= self._most or always:
                self._tell(text)
            else:
                self._left += 1

    def _over(self, end=False):
        if self._from is not None and (end or self._clock() - self._from >= self._minute):
            if self._left:
                self._tell(f"{self._left} more messages are left out here")
            self._from, self._count, self._left = None, 0, 0

    def check(self):
        """Names what was left out once the minute is over. Returns the seconds until then, or None."""
        with self._lock:
            self._over()
            return max(0.01, self._from + self._minute - self._clock()) if self._left else None

    def end(self):
        """The worker has ended."""
        with self._lock:
            self._over(end=True)


class Follower:
    """Reads what a worker adds to its file as it comes. macOS reports each change, so nothing runs in between."""

    def __init__(self, file, messages):
        self._fd, self._messages = os.dup(file.fileno()), messages
        self._at, self._rest = 0, b""
        self._ends, self._end = os.pipe()
        self._events = select.kqueue()
        self._events.control([
            select.kevent(self._fd, select.KQ_FILTER_VNODE, select.KQ_EV_ADD | select.KQ_EV_CLEAR, select.KQ_NOTE_WRITE | select.KQ_NOTE_EXTEND),
            select.kevent(self._ends, select.KQ_FILTER_READ, select.KQ_EV_ADD)], 0)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _read(self):
        # pread: the worker writes at the file's own position, which must not move.
        while data := os.pread(self._fd, 1 << 16, self._at):
            self._at += len(data)
            *lines, self._rest = (self._rest + data).split(b"\n")
            if len(self._rest) > 1 << 16:
                lines, self._rest = [*lines, self._rest], b""
            for line in lines:
                self._messages.add(line.decode(errors="replace"))

    def _run(self):
        over = False
        while not over:
            self._read()
            over = any(e.ident == self._ends for e in self._events.control(None, 2, self._messages.check()))
        self._read()
        self._messages.add(self._rest.decode(errors="replace"))
        self._messages.end()

    def stop(self):
        """After the worker's end: reads the rest first."""
        os.close(self._end)
        self._thread.join()
        self._events.close()
        os.close(self._ends)
        os.close(self._fd)
