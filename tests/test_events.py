import unittest
import torch
import metalport
from metalport.runtime import Unsupported


class Events(unittest.TestCase):
    def test_cpu(self):
        with metalport.enable('cpu') as active:
            for method in (active.event,active.allocated,active.unavailable_counter,active.default_queue):
                with self.assertRaises(Unsupported):
                    method()

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_mps(self):
        with metalport.enable('mps') as active:
            queue=active.default_queue(0)
            self.assertIs(queue,active.default_queue('cuda'))
            self.assertEqual(active.allocated(),torch.mps.current_allocated_memory())
            with self.assertRaises(Unsupported):
                active.event(enable_timing=1)
            for field in ('interprocess','blocking','external'):
                with self.assertRaises(Unsupported):
                    active.event(**{field:True})
            for arg in (1,'cuda:1','cpu'):
                with self.assertRaises(Unsupported):
                    active.allocated(arg)
            event=active.event()
            self.assertTrue(event.query())
            with self.assertRaises(Unsupported):
                event.wait()
            with self.assertRaises(Unsupported):
                queue.wait_stream(object())
            self.assertIs(queue.record_event(event),event)
            event.wait()
            event.synchronize()
            self.assertTrue(event.query())
            with self.assertRaises(Unsupported):
                event.elapsed_time(event)
        with self.assertRaises(Unsupported):
            event.record()
        with metalport.enable('mps') as other:
            with self.assertRaises(Unsupported):
                other.default_queue().wait_event(event)


class DefaultQueueLifetime(unittest.TestCase):
    def test_foreign_method_and_null_scope(self):
        from metalport.placement import record_stream
        class Tracker:
            def record_stream(self,value,*,offset):
                return value+offset
        with metalport.enable('cpu') as ctx:
            with ctx.stream(None):
                self.assertEqual(record_stream(Tracker().record_stream,2,offset=1),3)
            with self.assertRaises(Unsupported):
                ctx.stream(object())

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_retain_and_drain(self):
        import weakref
        from metalport.placement import record_stream
        with metalport.enable('mps') as ctx:
            queue=ctx.default_queue()
            with ctx.stream(queue),ctx.stream(None):
                t=torch.arange(32768,device='mps',dtype=torch.float32)[30:]
                storage=weakref.ref(t.untyped_storage())
                y=t.square()
                record_stream(t.record_stream,queue)
                del t
                self.assertIsNotNone(storage())
                self.assertEqual(len(queue._pending),1)
                ctx.synchronize()
                self.assertIsNone(storage())
                self.assertFalse(queue._pending)
                self.assertEqual(y[0].item(),900)
            with self.assertRaises(Unsupported):
                record_stream(torch.ones(2).record_stream,queue)
            with self.assertRaises(Unsupported):
                record_stream(y.record_stream,None)
            record_stream(y.record_stream,queue)
            torch.mps.synchronize()
            ctx.allocated()
            self.assertFalse(queue._pending)
        with metalport.enable('mps') as other:
            with self.assertRaises(Unsupported):
                other.stream(queue)
            with self.assertRaises(Unsupported):
                record_stream(y.record_stream,queue)
            with self.assertRaises(Unsupported):
                with queue.select():
                    pass

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_exception_drains_queue(self):
        from metalport.placement import record_stream
        with self.assertRaisesRegex(ValueError,'abort'):
            with metalport.enable('mps') as ctx:
                queue=ctx.default_queue()
                with ctx.stream(queue):
                    y=torch.ones(8192,device='mps')
                    record_stream(y.record_stream,queue)
                    raise ValueError('abort')
        self.assertFalse(queue._pending)


class Timing(unittest.TestCase):
    def exercise(self,fail=False):
        from unittest.mock import Mock, patch
        from metalport.events import Event
        from threading import RLock
        queue=Mock(_sequence=0,_lock=RLock())
        with patch('torch.mps.Event',side_effect=lambda **kw:Mock()), patch('metalport.events.record'):
            a,other,b=[Event(queue,True) for _ in range(3)]
            for e in (b,Event(queue),object()):
                with self.assertRaises(Unsupported):
                    a.elapsed_time(e)
            a.record()
            other.record()
            b.record()
            b.synchronize()
            queue.synchronize.assert_called_once()
            b._event.synchronize.assert_not_called()
            for action in (a.record,lambda:a.elapsed_time(a),lambda:b.elapsed_time(a)):
                with self.assertRaises(Unsupported):
                    action()
            b._event.query.return_value=False
            with self.assertRaises(Unsupported):
                a.elapsed_time(b)
            a._event.elapsed_time.assert_not_called()
            b._event.query.return_value=True
            if fail:
                a._event.elapsed_time.side_effect=RuntimeError('no ordered timestamps')
                for i in range(2):
                    with self.assertRaises(Unsupported):
                        a.elapsed_time(b)
            else:
                a._event.elapsed_time.return_value=1.25
                for i in range(3):
                    self.assertEqual(a.elapsed_time(b),1.25)
            a._event.elapsed_time.assert_called_once_with(b._event)
            with self.assertRaises(Unsupported):
                other.elapsed_time(b)
            other._event.elapsed_time.assert_not_called()
            foreign=Event(Mock(),True)
            with self.assertRaises(Unsupported):
                a.elapsed_time(foreign)

    def test_duration_cache(self):
        self.exercise()

    def test_consumed_on_failure(self):
        self.exercise(True)


class ReusableTiming(unittest.TestCase):
    def test_atomic_rearm_and_stale_interval(self):
        from unittest.mock import Mock, patch
        from metalport.events import Event
        from threading import RLock
        queue=Mock(_sequence=0,_lock=RLock())
        with patch('torch.mps.Event',side_effect=lambda **kw:Mock()) as factory, patch('metalport.events.record'):
            a,b=Event(queue,True),Event(queue,True)
            a.record()
            b.record()
            a._event.elapsed_time.return_value=1.25
            self.assertEqual(a.elapsed_time(b),1.25)
            old_a,old_b=a._event,b._event
            failed=Mock()
            failed.record.side_effect=RuntimeError('allocation')
            factory.side_effect=[failed,Mock(),Mock()]
            with self.assertRaises(RuntimeError):
                a.record()
            self.assertEqual(a.elapsed_time(b),1.25)
            a.record()
            with self.assertRaises(Unsupported):
                a.elapsed_time(b)
            b.record()
            self.assertIsNot(a._event,old_a)
            self.assertIsNot(b._event,old_b)
            a._event.elapsed_time.return_value=2.5
            self.assertEqual(a.elapsed_time(b),2.5)
            self.assertEqual(a.elapsed_time(b),2.5)
            a._event.elapsed_time.assert_called_once_with(b._event)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_untimed_fence_collects_retained_storage(self):
        import weakref
        with metalport.enable('mps') as ctx:
            queue=ctx.default_queue()
            x=torch.arange(8192,device='mps',dtype=torch.float32)[3:]
            ref=weakref.ref(x.untyped_storage())
            result=x.square()
            queue.retain(x)
            del x
            self.assertIsNotNone(ref())
            queue.record_event().synchronize()
            self.assertIsNone(ref())
            self.assertFalse(queue._pending)
            self.assertEqual(result[0].item(),9)
