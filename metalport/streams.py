"""Opt-in MPS stream pool with queue-local Metal command fences."""
from collections import deque
from contextlib import contextmanager
import math
from threading import get_ident
import weakref

import torch
from torch.overrides import TorchFunctionMode

from .queue_bridge import library
from .runtime import Unsupported, record


class _Marker:
    def __init__(self,stream,dependency=None):
        stream.check()
        self.lib=stream.pool.lib
        self.handle=self.lib.submit(stream._pointer,None if dependency is None else dependency.handle)
        if not self.handle:
            raise Unsupported("Unable to commit a Metal queue marker")
        weakref.finalize(self,self.lib.release_marker,self.handle)
        stream._tail=self

    def done(self,wait=False):
        status=(self.lib.finish if wait else self.lib.status_of)(self.handle)
        if status<0 or (wait and not status):
            raise RuntimeError("Metal queue marker failed")
        return bool(status)


class NativeEvent:
    def __init__(self,pool,enable_timing=False,blocking=False,interprocess=False,external=False):
        if type(enable_timing) is not bool or blocking or interprocess or external:
            raise Unsupported("Expected a local, nonblocking event")
        self.pool=pool
        self.timed=enable_timing
        self.marker=None
        self.queue=None
        self.order=0

    def record(self,stream=None):
        q=self.pool.validate(stream)
        self.marker=_Marker(q)
        self.queue=q
        self.pool.sequence+=1
        self.order=self.pool.sequence
        record('stream/native_record')

    def wait(self,stream=None):
        q=self.pool.validate(stream)
        if self.marker is None:
            raise Unsupported("Record the event before waiting")
        q._tail=_Marker(q,self.marker)
        record('stream/native_wait')

    def query(self):
        self.pool.check()
        return self.marker is None or self.marker.done()

    def synchronize(self):
        self.pool.check()
        if self.marker is not None:
            self.marker.done(True)
            self.queue.collect()

    def elapsed_time(self,end_event):
        self.pool.check()
        if (not self.timed or not isinstance(end_event,NativeEvent) or not end_event.timed
                or end_event.pool is not self.pool or self.queue is not end_event.queue
                or not self.order or self.order>=end_event.order or not self.query() or not end_event.query()):
            raise Unsupported("Expected two completed ordered timing markers on one stream")
        timestamp=self.pool.lib.timestamp
        start,end=timestamp(self.marker.handle),timestamp(end_event.marker.handle)
        if not 0<start<=end or not math.isfinite(end):
            raise Unsupported("Metal did not provide valid GPU timestamps")
        return (end-start)*1000


class _Lifetime(TorchFunctionMode):
    """Protect temporary and pinned buffers until the selected queue finishes."""
    def __init__(self):
        self.keep={}

    def remember(self,values):
        if isinstance(values,torch.Tensor):
            if values.layout==torch.strided and (values.is_mps or values.is_cpu):
                storage=values.untyped_storage()
                self.keep[id(storage)]=storage
        elif isinstance(values,(tuple,list,dict)):
            for v in (values.values() if isinstance(values,dict) else values):
                self.remember(v)

    def __torch_function__(self,func,types,args=(),kwargs=None):
        self.remember(args)
        self.remember(kwargs)
        result=func(*args,**(kwargs or {}))
        self.remember(result)
        return result


class NativeQueue:
    def __init__(self,pool,pointer):
        self.pool=pool
        self._pointer=pointer
        self.device=torch.device('mps')
        self._pending=deque()
        self._tail=None

    def check(self):
        self.pool.check()

    @contextmanager
    def select(self):
        self.check()
        previous=self.pool.current
        lib=self.pool.lib
        self.collect()
        guard=_Lifetime()
        lib.select_queue(self._pointer)
        self.pool.current=self
        try:
            with guard:
                yield
        finally:
            try:
                self._tail=_Marker(self)
                if guard.keep:
                    self._pending.append((self._tail,guard.keep))
            except BaseException:
                torch.mps.synchronize()
                raise
            finally:
                self.pool.current=previous
                lib.select_queue(previous._pointer)

    def record_event(self,event=None):
        if event is None:
            event=NativeEvent(self.pool)
        self.pool.event(event).record(self)
        return event

    def wait_event(self,event):
        self.pool.event(event).wait(self)

    def wait_stream(self,stream):
        if stream is None:
            raise Unsupported("Expected an originating stream")
        self.wait_event(self.pool.validate(stream).record_event())

    def retain(self,tensor):
        self.check()
        if not tensor.is_mps or tensor.layout!=torch.strided:
            raise Unsupported("Expected strided MPS storage")
        self.collect()
        self._pending.append((_Marker(self),tensor.untyped_storage()))
        record('stream/native_retain')

    def collect(self):
        self.check()
        while self._pending and self._pending[0][0].done():
            self._pending.popleft()

    def query(self):
        self.check()
        if self is self.pool.default or self is self.pool.current:
            raise Unsupported("Use an explicit event to query a live submission context")
        ready=self._tail is None or self._tail.done()
        if ready:
            self.collect()
        return ready

    def synchronize(self):
        self._tail=_Marker(self)
        self._tail.done(True)
        self._pending.clear()


class NativePool:
    def __init__(self,owner):
        self.lib=library()
        self.thread=get_ident()
        self.owner=weakref.ref(owner)
        self.sequence=0
        if not self.lib.primary() or self.lib.primary()!=self.lib.current():
            raise Unsupported("Enter native streams from the default queue")
        self.current=self.default=NativeQueue(self,self.lib.primary())
        self.streams=[self.default]

    def check(self):
        from .placement import _active
        if (get_ident()!=self.thread or self.owner() is None or self.owner() is not _active.get()
                or self.lib.current()!=self.current._pointer):
            raise Unsupported("Stream used outside its originating thread, queue or session")

    def validate(self,stream):
        self.check()
        if stream is None:
            return self.current
        if not any(s is stream for s in self.streams):
            raise Unsupported("Foreign stream")
        return stream

    def event(self,event):
        self.check()
        if not isinstance(event,NativeEvent) or event.pool is not self:
            raise Unsupported("Foreign event")
        return event

    def create(self):
        self.check()
        if len(self.streams)>32:
            raise Unsupported("Native MPS stream pool exhausted")
        pointer=self.lib.pooled()
        if not pointer or any(s._pointer==pointer for s in self.streams):
            raise Unsupported("No distinct MPS stream available")
        stream=NativeQueue(self,pointer)
        self.streams.append(stream)
        record('stream/native_pool')
        return stream

    def drain(self):
        self.check()
        torch.mps.synchronize()
        for stream in self.streams:
            stream.synchronize()
