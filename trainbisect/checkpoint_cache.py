"""Bounded LRU cache for trusted CPU checkpoint snapshots."""

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import torch


def estimate_size(value, seen=None):
    """Estimate the retained memory of a checkpoint."""

    if seen is None:
        seen = set()

    identity = id(value)

    if identity in seen:
        return 0

    seen.add(identity)

    size = sys.getsizeof(value)

    if isinstance(value, torch.Tensor):
        storage = value.untyped_storage()

        key = (
            "storage",
            str(value.device),
            storage.data_ptr(),
        )

        if key not in seen:
            seen.add(key)
            size += storage.nbytes()

        return size

    if isinstance(value, np.ndarray):
        return size + value.nbytes

    if isinstance(value, dict):
        return size + sum(
            estimate_size(key, seen)
            + estimate_size(item, seen)
            for key, item in value.items()
        )

    if isinstance(
        value, (list, tuple, set, frozenset)
    ):
        return size + sum(
            estimate_size(item, seen)
            for item in value
        )

    return size


@dataclass
class CacheEntry:
    snapshot: dict
    fingerprint: tuple
    size_bytes: int


class CheckpointCache:
    """Cache checkpoint snapshots with LRU eviction."""

    def __init__(
        self,
        max_entries: int = 4,
        max_bytes: int = 128 * 1024 * 1024,
    ):
        if max_entries < 0:
            raise ValueError(
                "Cache entry limit cannot be negative"
            )

        if max_bytes < 0:
            raise ValueError(
                "Cache byte limit cannot be negative"
            )

        self.max_entries = max_entries
        self.max_bytes = max_bytes

        self._entries = OrderedDict()
        self._current_bytes = 0

        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @staticmethod
    def _fingerprint(path):
        stat = path.stat()

        return (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )

    def invalidate(self, path):
        """Remove a checkpoint from the cache."""

        path = Path(path).resolve()

        entry = self._entries.pop(path, None)

        if entry is not None:
            self._current_bytes -= entry.size_bytes

    def clear(self):
        """Release all cached snapshots."""

        self._entries.clear()
        self._current_bytes = 0

    def reset_statistics(self):
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, path, loader):
        """Return an isolated checkpoint snapshot."""

        path = Path(path).resolve()

        try:
            fingerprint = self._fingerprint(path)
        except FileNotFoundError:
            self.invalidate(path)
            raise

        entry = self._entries.get(path)

        if entry is not None:
            if entry.fingerprint == fingerprint:
                self.hits += 1

                self._entries.move_to_end(path)

                return deepcopy(entry.snapshot)

            self.invalidate(path)

        self.misses += 1

        snapshot = loader(path)

        if self._fingerprint(path) != fingerprint:
            raise RuntimeError(
                "Checkpoint changed during loading"
            )

        if (
            self.max_entries == 0
            or self.max_bytes == 0
        ):
            return snapshot

        try:
            size = estimate_size(snapshot)
        except (NotImplementedError, RuntimeError):
            # Some tensor layouts have no single storage to count.
            # They remain usable without retaining them in the cache.
            return snapshot

        # Oversized checkpoints are loaded normally
        # without being retained in the cache.
        if size > self.max_bytes:
            return snapshot

        while self._entries and (
            len(self._entries) >= self.max_entries
            or self._current_bytes + size
            > self.max_bytes
        ):
            _, removed = self._entries.popitem(
                last=False
            )

            self._current_bytes -= removed.size_bytes
            self.evictions += 1

        self._entries[path] = CacheEntry(
            snapshot=snapshot,
            fingerprint=fingerprint,
            size_bytes=size,
        )

        self._current_bytes += size

        # Never expose the retained snapshot directly.
        return deepcopy(snapshot)

    @property
    def current_bytes(self):
        return self._current_bytes

    @property
    def hit_rate(self):
        requests = self.hits + self.misses

        if requests == 0:
            return 0.0

        return self.hits / requests

    def statistics(self):
        return {
            "entries": len(self._entries),
            "estimated_bytes": self._current_bytes,
            "max_entries": self.max_entries,
            "max_bytes": self.max_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": self.hit_rate,
        }

    def __len__(self):
        return len(self._entries)
