"""Lazy compiler registration shared with dependency-free source inspection."""
from contextvars import ContextVar

reserve_kv = ContextVar("metalport_reserve_kv", default=False)
transformers_fp32 = ContextVar('metalport_transformers_fp32', default=False)
_active = ContextVar('metalport_compiler', default=None)


def enabled():
    return _active.get() is not None
