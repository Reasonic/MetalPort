"""Optional native stream fences for the tested macOS PyTorch build."""
from functools import lru_cache
from pathlib import Path
import ctypes as C
import subprocess
import sys
import tempfile
import torch
from .runtime import Unsupported

_REVISION='08187d9e0fba026dc8217405802ab5381dc88d90'

# Compile against the active wheel, including its own MPSStream layout.
# No user code, flags, filenames or downloaded binaries enter this bridge.
_SOURCE=r"""
#include <ATen/mps/MPSStream.h>
using namespace at::mps;
struct MPQueueFence {
    id<MTLSharedEvent> signal;
    id<MTLCommandBuffer> command;
};

extern "C" {
MPSStream* current() { return getCurrentMPSStream(); }
MPSStream* primary() { return getDefaultMPSStream(); }
MPSStream* pooled() { return getStreamFromPool(); }
void select_queue(MPSStream *s) { setCurrentMPSStream(s); }
MPQueueFence* submit(MPSStream* stream, MPQueueFence* dependency) {
    @autoreleasepool {
        auto* event = new MPQueueFence();
        __block bool ok = false;
        dispatch_sync(stream->queue(), ^{
            try {
                stream->synchronize(SyncType::COMMIT);
                id<MTLCommandQueue> queue = stream->commandQueue();
                event->signal = [queue.device newSharedEvent];
                event->command = [queue commandBuffer];
                if (!event->signal || !event->command) return;
                if (dependency) [event->command encodeWaitForEvent:dependency->signal value:1];
                [event->command encodeSignalEvent:event->signal value:1];
                [event->command commit];
                ok = true;
            } catch (...) { ok=false; }
        });
        if (!ok) { delete event; return nullptr; }
        return event;
    }
}
int status_of(MPQueueFence* e) {
    auto state=e->command.status;
    return state==MTLCommandBufferStatusError ? -1 : int(state==MTLCommandBufferStatusCompleted);
}
int finish(MPQueueFence* e) {
    @autoreleasepool { [e->command waitUntilCompleted]; return status_of(e); }
}
double timestamp(MPQueueFence* e) { return e->command.GPUEndTime; }
void release_marker(MPQueueFence* e) { delete e; }
}
"""


@lru_cache(maxsize=1)
def library():
    if sys.platform!='darwin' or torch.version.git_version!=_REVISION:
        raise Unsupported("Native stream pools require the verified PyTorch MPS revision")
    root=Path(torch.__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix='metalport-stream-') as folder:
        target=Path(folder)/'streams.dylib'
        command=['/usr/bin/xcrun','clang++','-std=c++20','-fobjc-arc','-fblocks','-dynamiclib',
                 '-I'+str(root/'include'),'-L'+str(root/'lib'),'-Wl,-rpath,'+str(root/'lib'),
                 '-ltorch_cpu','-lc10','-framework','Metal','-framework','Foundation',
                 '-framework','MetalPerformanceShaders','-framework','MetalPerformanceShadersGraph',
                 '-x','objective-c++','-','-o',str(target)]
        proc=subprocess.run(command,input=_SOURCE,text=True,capture_output=True,timeout=90)
        if proc.returncode:
            raise Unsupported('Native stream helper build failed: '+proc.stderr[:1200])
        lib=C.CDLL(str(target))
    ptr=C.c_void_p
    for name,output,inputs in [('current',ptr,[]),('primary',ptr,[]),('pooled',ptr,[]),
            ('select_queue',None,[ptr]),('submit',ptr,[ptr,ptr]),('finish',C.c_int,[ptr]),
            ('status_of',C.c_int,[ptr]),('timestamp',C.c_double,[ptr]),('release_marker',None,[ptr])]:
        fn=getattr(lib,name)
        fn.restype=output
        fn.argtypes=inputs
    return lib
