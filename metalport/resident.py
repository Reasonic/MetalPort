"""Bounded, process-local residency for serial inference requests."""


class ResidentCache:
    """Keep only the last key/value per named slot. Callers own the slot names.

    Include every setting affecting the value in the key. Do not share this
    object across threads, model revisions or tenants. No persistent storage.
    """

    def __init__(self, *slots):
        self._slots = frozenset(slots)
        self._entries = {}

    def get(self, slot, key, load):
        if slot not in self._slots:
            raise KeyError(slot)
        if slot in self._entries and self._entries[slot][0] == key:
            return self._entries[slot][1], True
        self._entries.pop(slot, None)
        value = load()
        self._entries[slot] = (key, value)
        return value, False

    def clear(self):
        self._entries.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.clear()
