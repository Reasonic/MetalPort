"""Read the Mac's PSTR system power sensor. No root access or SMC writes."""
import ctypes as ct
import math
import struct
import time


class SystemPower:
    """Private macOS interface. Require the known float layout and fail closed."""
    def __enter__(self):
        lib = ct.CDLL('/System/Library/Frameworks/IOKit.framework/IOKit')
        self.lib = lib
        u, ptr = ct.c_uint32, ct.c_void_p
        lib.IOServiceMatching.argtypes = [ct.c_char_p]
        lib.IOServiceMatching.restype = ptr
        lib.IOServiceGetMatchingService.argtypes = [u, ptr]
        lib.IOServiceGetMatchingService.restype = u
        lib.IOServiceOpen.argtypes = [u, u, u, ct.POINTER(u)]
        lib.IOConnectCallStructMethod.argtypes = [u, u, ptr, ct.c_size_t, ptr, ct.POINTER(ct.c_size_t)]
        task = u.in_dll(ct.CDLL(None), 'mach_task_self_')
        service = lib.IOServiceGetMatchingService(0, lib.IOServiceMatching(b'AppleSMC'))
        if not service:
            raise RuntimeError('No AppleSMC service')
        self.conn = u()
        try:
            status = lib.IOServiceOpen(service, task, 0, ct.byref(self.conn))
            if status:
                raise RuntimeError(f'SMC unavailable ({status & 0xffffffff:#x})')
        finally:
            lib.IOObjectRelease(service)
        try:
            length, data_type = struct.unpack_from('<II', self._read(info=True), 28)
            if length != 4 or data_type != int.from_bytes(b'flt ', 'big'):
                raise RuntimeError(f'Unsupported PSTR format {length} {data_type:#x}')
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *exc):
        self.lib.IOServiceClose(self.conn)

    def _read(self, *, info=False):
        # 80-byte AppleSMC key data structure. Only the PSTR metadata and
        # four-byte value are requested. Selector 2 uses the struct interface.
        request = ct.create_string_buffer(80)
        reply = ct.create_string_buffer(80)
        struct.pack_into('<I', request, 0, int.from_bytes(b'PSTR','big'))
        struct.pack_into('<I', request, 28, 0 if info else 4)
        request[42] = 9 if info else 5
        size = ct.c_size_t(80)
        rc = self.lib.IOConnectCallStructMethod(self.conn, 2, request, 80, reply, ct.byref(size))
        if rc or size.value != 80 or reply.raw[40]:
            raise RuntimeError(f'PSTR read failed ({rc & 0xffffffff:#x}, {size.value}, {reply.raw[40]})')
        return reply.raw

    def watts(self):
        value, = struct.unpack_from('<f', self._read(), 48)
        if not math.isfinite(value) or not 0 < value < 500:
            raise RuntimeError(f'Invalid PSTR reading {value}')
        return value


if __name__ == '__main__':
    with SystemPower() as sensor:
        for i in range(10):
            print(round(time.monotonic(), 3), sensor.watts(), flush=True)
            time.sleep(.2)


def summarize(points, items):
    """Integrate timestamped watts with the trapezoidal rule, no idle subtraction."""
    if items <= 0 or len(points) < 2 or points[0][0] != 0:
        raise ValueError('Need positive work and a trace starting at zero')
    joules = 0.
    for (t0, w0), (t1, w1) in zip(points, points[1:]):
        if not (t0 < t1 and all(math.isfinite(v) and 0 < v < 500 for v in (w0, w1))):
            raise ValueError('Invalid power trace')
        joules += (t1 - t0) * (w0 + w1) / 2
    elapsed = points[-1][0]
    return dict(items=items, seconds=elapsed, joules=joules, watts=joules/elapsed,
                items_per_s=items/elapsed, joules_per_item=joules/items,
                items_per_wh=3600*items/joules)


def measure(forward, sync, *, seconds=14, batch=1):
    """The caller warms the resident network first. Sample at about 10 Hz."""
    import threading
    with SystemPower() as sensor:
        points, errors = [], []
        done = threading.Event()
        def collect():
            try:
                while not done.wait(.1):
                    w = sensor.watts()
                    points.append((time.perf_counter(), w))
            except Exception as exc:
                errors.append(exc)
        sampler = threading.Thread(target=collect)
        sync()
        initial = sensor.watts()
        start = time.perf_counter()
        n = 0
        sampler.start()
        try:
            while True:
                out = forward()
                sync()
                n += batch
                end = time.perf_counter()
                if end - start >= seconds:
                    break
            final = sensor.watts()
        finally:
            done.set()
            sampler.join()
    if errors:
        raise errors[0]
    trace = [(0., initial), *((t-start, w) for t,w in points if start < t < end), (end-start, final)]
    gap = max(b[0]-a[0] for a,b in zip(trace,trace[1:]))
    updates = sum(b[1]!=a[1] for a,b in zip(trace,trace[1:]))
    if gap > .45 or updates < 5 or end-start < 8:
        raise RuntimeError(f'Insufficient samples, gap {gap:.2f} s, {updates} updates')
    return out, dict(**summarize(trace,n), power_changes=updates, max_gap_s=gap, seconds_watts=trace)


def steady(forward, sync):
    sync()
    until = time.perf_counter()+3
    while time.perf_counter() < until:
        forward()
        sync()
    return measure(forward, sync)
