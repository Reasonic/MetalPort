"""CuPy-style contexts over verified MPS queues. No fabricated stream handles."""
from ..runtime import Unsupported,record


def session():
    from ..placement import _active
    from .._compiler_state import enabled
    state=_active.get()
    if state is None or state.device!='mps' or not enabled():
        raise Unsupported('Expected MPS compiler mode')
    return state


def current():
    state=session()
    q=state.current_queue()
    entry=getattr(state,'_cupy_streams',{}).get(q)
    if entry is not None:
        return entry
    return external(q)


def unwrap(stream):
    return stream.queue if isinstance(stream,Stream) else stream


def external(ptr, device_id=-1):
    """Borrow an existing queue, never interpret integer CUDA addresses."""
    state=session()
    if type(device_id) is not int or device_id not in (-1,0):
        raise Unsupported("Expected device zero")
    if ptr is not state.default_queue():
        if ptr is None or not state._pool:
            raise Unsupported("Expected a live MetalPort stream")
        state._pool.validate(ptr)
    ptr.check()
    if not hasattr(state,"_cupy_streams"):
        state._cupy_streams={}
    if ptr not in state._cupy_streams:
        stream=Stream.__new__(Stream)
        stream.queue=ptr
        stream.stack=[]
        state._cupy_streams[ptr]=stream
    record("cupy/borrowed_queue")
    return state._cupy_streams[ptr]


class Stream:
    @property
    def ptr(self):
        self.check()
        return self.queue

    @property
    def done(self):
        self.check()
        if not hasattr(self.queue,"query"):
            raise Unsupported("Use a recorded event to query the default queue")
        return self.queue.query()

    def __init__(self,null=False,non_blocking=False,ptds=False,priority=0):
        state=session()
        if (type(null) is not bool or type(non_blocking) is not bool or ptds is not False
                or null==non_blocking or type(priority) is not int or priority):
            raise Unsupported('Use Stream(non_blocking=True) or Stream(null=True)')
        self.queue=state.default_queue() if null else state.new_stream()
        if not hasattr(state,'_cupy_streams'):
            state._cupy_streams={}
        state._cupy_streams.setdefault(self.queue,self)
        self.stack=[]

    def __enter__(self):
        scope=session().stream(self.queue)
        scope.__enter__()
        self.stack.append(scope)
        record('cupy/stream_context')
        return self

    def __exit__(self,*exc):
        return self.stack.pop().__exit__(*exc)

    def check(self):
        self.queue.check()

    def synchronize(self):
        self.queue.synchronize()

    def record(self,event=None):
        if event is None:
            event=Event(disable_timing=True)
        event.record(self)
        return event

    def wait_event(self,event):
        if not isinstance(event,Event):
            raise Unsupported('Expected a local CuPy event')
        self.queue.wait_event(event.event)


class Event:
    def __init__(self,block=False,disable_timing=False,interprocess=False):
        if type(disable_timing) is not bool or block is not False or interprocess is not False:
            raise Unsupported('Only local asynchronous events are available')
        self.event=session().event(enable_timing=not disable_timing)

    def record(self,stream=None):
        self.event.record(unwrap(current() if stream is None else stream))

    def synchronize(self):
        self.event.synchronize()

    @property
    def done(self):
        return self.event.query()
