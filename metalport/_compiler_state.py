"""Lazy compiler registration shared with dependency-free source inspection."""
from contextvars import ContextVar

_active = ContextVar('metalport_compiler', default=None)


def enabled():
    return _active.get() is not None
