"""Dependencies on the actual default MPS queue."""
from collections import deque
from contextlib import contextmanager
import math
from threading import RLock
import torch
from .runtime import Unsupported,record


class Event:
    def __init__(self,queue,enable_timing=False,blocking=False,interprocess=False,external=False):
        if type(enable_timing) is not bool or blocking or interprocess or external:
            raise Unsupported("Only local MPS events without external handles are supported")
        self._queue=queue
        self._timed=enable_timing
        self._order=0
        self._measured=False
        self._start=None
        self._elapsed=None
        self._event=torch.mps.Event(enable_timing=enable_timing)
        self._recorded=False
        record('event/mps')

    def _check(self,stream=None):
        self._queue.check()
        if stream is not None and stream is not self._queue:
            raise Unsupported("Cannot use events across queues or sessions")

    def record(self,stream=None):
        self._check(stream)
        with self._queue._lock:
            if self._timed and self._recorded:
                if not self._measured or (self._start is not None and self._elapsed is None):
                    raise Unsupported("Read a completed interval before recording its timed events again")
                # Each measurement consumes a native notification. Allocate
                # and record first so a failure leaves the previous pair intact.
                fresh=torch.mps.Event(enable_timing=True)
                fresh.record()
                self._event=fresh
                self._measured=False
                self._start=self._elapsed=None
                record('event/rearm')
            else:
                self._event.record()
            self._recorded=True
            if self._timed:
                self._queue._sequence+=1
                self._order=self._queue._sequence

    def wait(self,stream=None):
        self._check(stream)
        with self._queue._lock:
            if not self._recorded:
                raise Unsupported("Record an event before waiting for it")
            self._event.wait()
        record('event/wait')

    def query(self):
        self._check()
        with self._queue._lock:
            return self._event.query() if self._recorded else True

    def synchronize(self):
        self._check()
        with self._queue._lock:
            if self._recorded:
                # Native event.synchronize can consume the timing notification.
                if self._timed:
                    self._queue.synchronize()
                else:
                    self._event.synchronize()
                    self._queue.collect()

    def elapsed_time(self,end_event):
        self._check()
        if not self._timed or not isinstance(end_event,Event) or not end_event._timed:
            raise Unsupported("Timing requires two local timing events")
        end_event._check(self._queue)
        with self._queue._lock:
            if not self._order or end_event._order<=self._order:
                raise Unsupported("Record two distinct timing events in start-to-end order")
            # MPSEventPool consumes the end marker's CPU notification. A
            # second native read of that marker can wait indefinitely.
            if end_event._start is not None:
                if end_event._start!=self._order or end_event._elapsed is None:
                    raise Unsupported("This timing end marker is already consumed")
                record('event/timing_cached')
                return end_event._elapsed
            if not self.query() or not end_event.query():
                raise Unsupported("Synchronize timing events before reading them")
            end_event._start=self._order
            try:
                ms=self._event.elapsed_time(end_event._event)
            except RuntimeError as error:
                raise Unsupported("MPS could not resolve this timing interval") from error
            if not math.isfinite(ms) or ms<=0:
                raise Unsupported("Invalid MPS timing interval")
            end_event._elapsed=ms
            self._measured=end_event._measured=True
            record('event/timing')
            return ms


class DefaultQueue:
    def __init__(self,owner):
        import weakref
        self.owner=weakref.ref(owner)
        self.device=torch.device('mps')
        self._pending=deque()
        self._sequence=0
        self._lock=RLock()

    def check(self):
        from .placement import _active
        if _active.get() is None or _active.get() is not self.owner():
            raise Unsupported("MPS queue outside its originating session")

    @contextmanager
    def select(self):
        self.check()
        record('stream/default_context')
        yield

    def retain(self,tensor):
        """Keep storage alive through work already submitted to the only queue."""
        self.check()
        if not tensor.is_mps or tensor.layout!=torch.strided:
            raise Unsupported("Expected strided MPS storage on the default queue")
        with self._lock:
            self.collect()
            storage=tensor.untyped_storage()
            marker=self.record_event()
            self._pending.append((marker,storage))
            record('stream/retain')

    def collect(self):
        self.check()
        with self._lock:
            while self._pending and self._pending[0][0].query():
                self._pending.popleft()

    def drain(self):
        if self._pending:
            self.synchronize()

    def record_event(self,event=None):
        self.check()
        if event is None:
            event=Event(self)
        if not isinstance(event,Event):
            raise Unsupported("Expected a local event")
        event.record(self)
        return event

    def wait_event(self,event):
        if not isinstance(event,Event):
            raise Unsupported("Expected a local event")
        event.wait(self)

    def wait_stream(self,stream):
        self.check()
        if stream is not self:
            raise Unsupported("Only one default MPS queue is exposed")

    def synchronize(self):
        self.check()
        with self._lock:
            torch.mps.synchronize()
            self._pending.clear()
